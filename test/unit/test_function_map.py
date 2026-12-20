# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""CPU regressions for Function Map publication, ownership, and fallback."""

import gc
import weakref
import unittest
from contextlib import contextmanager
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import triton
import tvm_ffi as runtime
from torch.fx.experimental.symbolic_shapes import ShapeEnv

from trident.backend import TridentGraphModule
from trident.core import ir, register_all_dialects
from trident.triton_dispatch import (
    ArgSchema,
    DispatchSite,
    policy_fingerprint,
    FunctionRouteSpec,
    RouteFieldSpec,
    compute_field_code,
    compute_route_key,
    route_key_for_capture,
    FunctionRouteVersion,
    LauncherRecord,
    PendingDispatchCase,
    build_function_route_spec,
    _operand_jit_compatible,
    function_route_attr,
    build_tuner_guard,
    canonical_body_key,
    eligible,
    execute_fallback,
)
from test.unit.test_triton_dispatch import align, exact, log, tuner


def make_site(names=("m",)):
    indices = tuple(range(len(names)))
    schema = ArgSchema(indices, names, ("!tvm_ffi_abi.int",) * len(names), ())
    site = SimpleNamespace(
        arg_schema=schema,
        function_route_spec=FunctionRouteSpec(
            "unit",
            tuple(RouteFieldSpec(i, 0, 1024, "align32", "align16") for i in indices),
            (),
            (),
            indices,
        ),
        device=0,
        source_tuner=None,
        semantic_epoch=lambda: ("epoch",),
        same_semantic_epoch=lambda: True,
    )
    site.active_function_version = FunctionRouteVersion(
        site, object(), Mock(return_value=None), Mock(), site.semantic_epoch()
    )
    return site


def make_spec():
    return PendingDispatchCase(
        (),
        (("constant", 1),),
        b"binary",
        80,
        "kernel",
        (),
        (),
        (("const", 1),) * 3,
        (32, 1, 1),
        0,
    )


def record_for(site, spec):
    return LauncherRecord(
        canonical_body_key(site, spec),
        spec.cubin,
        site.arg_schema,
        object(),
        Mock(),
        "launcher",
    )


class FunctionMapUnitTest(unittest.TestCase):
    def build_route(
        self,
        strategies,
        observed=None,
        extra=0,
        param_overrides=None,
        *,
        keys=None,
        specializations=None,
    ):
        names = tuple(f"key_{i}" for i in range(len(strategies) + extra))
        observed = observed or (64,) * len(names)
        source = tuner(keys or list(names[: len(strategies)]), strategies)
        param = SimpleNamespace(
            do_not_specialize=False, do_not_specialize_on_alignment=False
        )
        site = SimpleNamespace(
            source_tuner=source,
            names=names,
            jit_fn=SimpleNamespace(
                params=[
                    SimpleNamespace(
                        **(vars(param) | (param_overrides or {}).get(i, {}))
                    )
                    for i in range(len(names))
                ]
            ),
        )
        types = tuple(
            "!tvm_ffi_abi.tensor"
            if isinstance(value, torch.Tensor)
            else "!tvm_ffi_abi.int"
            for value in observed
        )
        schema = ArgSchema(tuple(range(len(names))), names, types, ())
        spec = replace(
            make_spec(),
            tuner_guard=build_tuner_guard(source, names, observed),
            specializations=specializations
            or (("variable", (("kind", "i32"),)),) * len(names),
        )
        dynamic = [
            SimpleNamespace(owner=SimpleNamespace(name="test.operand"), type=ty)
            for ty in types
        ]
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            with patch("trident.triton_dispatch.eligible", return_value=True):
                info = build_function_route_spec(
                    site, spec, dynamic, observed, schema, "unit"
                )
        return site, spec, info

    def test_function_route_attribute_and_site_names(self):
        ctx = ir.Context()
        register_all_dialects(ctx)
        with ctx, ir.Location.unknown(ctx):
            route = FunctionRouteSpec(
                "site-name",
                (RouteFieldSpec(0, 0, 1024, "align32", "align16"),),
                (),
                (),
                (0,),
            )
            self.assertEqual(route.sanitized_site, "encoded.736974652d6e616d65")
            self.assertIn("schema_indices = [0]", str(function_route_attr(route)))

    def test_integer_abi_limits_tuner_and_jit_fields(self):
        specializations = (
            ("variable", (("kind", "i8"),)),
            ("variable", (("kind", "i16"), ("is_unsigned", True))),
        )
        _, _, (route, _) = self.build_route(
            [align], extra=1, specializations=specializations
        )
        self.assertEqual(
            [(f.min_value, f.max_value) for f in route.fields], [(0, 127), (0, 65535)]
        )
        self.assertIsNotNone(compute_route_key(route, (127, 65535)))
        for values in ((128, 0), (64, -1), (64, 65536)):
            self.assertIsNone(compute_route_key(route, values))

    def test_duplicate_tuner_key_requires_matching_strategies(self):
        keys = ["key_0", "key_0"]
        self.assertIsNone(self.build_route([align, log], keys=keys)[2])
        _, _, (route, _) = self.build_route([align, align], keys=keys)
        self.assertEqual([f.operand_index for f in route.fields], [0, 1])
        self.assertEqual(route.fields[1].strategy, "jit_only")

    def test_non_tuner_alignment_opt_out_stays_residual(self):
        site, spec, (route, key) = self.build_route(
            [align],
            extra=1,
            param_overrides={1: {"do_not_specialize_on_alignment": True}},
        )
        self.assertEqual([f.operand_index for f in route.fields], [0])
        self.assertEqual(route.residual_key[1], ((1, spec.specializations[1]),))
        site.function_route_spec = route
        self.assertEqual(route_key_for_capture(site, spec, (64, 1)), key)

    def test_linear_three_keys_cover_full_domain_without_collisions(self):
        from itertools import product

        _, _, (route, initial) = self.build_route([align] * 3)
        self.assertEqual([f.max_value for f in route.fields], [2147483647] * 3)
        self.assertEqual(initial, compute_route_key(route, (64, 64, 64)))
        classes = {}
        for values in product((0, 1, 2, 16, 33, 48, 64, 65, 2147483647), repeat=3):
            key = compute_route_key(route, values)
            signature = tuple((align(v), v % 16 == 0) for v in values)
            self.assertEqual(len(key), 3)
            self.assertTrue(all(word >= 0 for word in key))
            self.assertEqual(classes.setdefault(key, signature), signature)
        for idx in range(3):
            for invalid in (-1, 1 << 31):
                values = [64] * 3
                values[idx] = invalid
                self.assertIsNone(compute_route_key(route, values))

    def test_bmm_five_keys_and_four_jit_guards_have_no_residual_thrashing(self):
        from itertools import product

        site, spec, (route, _) = self.build_route(
            [log] * 3 + [align] * 2, (1, 64, 64, 64, 64, 64, 1, 64, 1), extra=4
        )
        self.assertEqual(len(route.fields), 9)
        self.assertEqual([f.strategy for f in route.fields[5:]], ["jit_only"] * 4)
        self.assertEqual(route.residual_guard_attrs, ())
        site.function_route_spec = route
        keys = set()
        for k, stride_bk, stride in product((64, 128, 129, 200), (32, 64), (1, 17, 32)):
            observed = (1, 64, k, k, stride_bk, stride, 1, k, 1)
            captured = replace(
                spec,
                tuner_guard=build_tuner_guard(site.source_tuner, site.names, observed),
                specializations=tuple(
                    ("constant", 1)
                    if v == 1
                    else ("variable", (("kind", "i32"), ("divisibility", 16)))
                    if v % 16 == 0
                    else ("variable", (("kind", "i32"), ("not_divisible", 16)))
                    for v in observed
                ),
            )
            key = compute_route_key(route, observed)
            self.assertIsNotNone(key)
            self.assertEqual(route_key_for_capture(site, captured, observed), key)
            self.assertNotIn(key, keys)
            keys.add(key)

    def test_many_align32_keys_supported(self):
        _, _, (route, key) = self.build_route([align] * 7)
        self.assertEqual(len(key), 7)
        self.assertIsNone(compute_route_key(route, 64))
        self.assertIsNotNone(self.build_route([align] * 3, (33554241, 64, 64))[2])

    def test_dynamic_default_exact_keys(self):
        lo, hi = -(1 << 31), (1 << 31) - 1
        site, spec, (route, key) = self.build_route([align, exact], (64, -16))
        self.assertEqual(route.fields[1], RouteFieldSpec(1, lo, hi, "exact", "align16"))
        self.assertEqual(key[1], 2 * (-16 - lo) + 1)
        site.function_route_spec = route
        for n in (lo, -15, 0, 1, hi):
            values = (64, n)
            guard = build_tuner_guard(site.source_tuner, site.names, values)
            self.assertIn(("int_range", 1, n, n), guard)
            self.assertEqual(
                route_key_for_capture(site, replace(spec, tuner_guard=guard), values),
                (key[0], 2 * (n - lo) + int(n % 16 == 0)),
            )
        for n in (lo - 1, hi + 1, True, 2.5, "3"):
            self.assertIsNone(self.build_route([exact], (n,))[2])
        _, _, (route, key) = self.build_route(
            [exact],
            (-128,),
            param_overrides={0: {"do_not_specialize": True}},
            specializations=(("variable", (("kind", "i8"),)),),
        )
        self.assertEqual(route.fields, (RouteFieldSpec(0, -128, 127, "exact", "none"),))
        self.assertEqual(key, (0,))

    def test_tensor_alignment_capture_preserves_dtype(self):
        base = torch.empty(17, dtype=torch.float32)
        aligned, offset = base[:-1], base[1:]
        dtype = (
            ("kind", "!llvm.ptr"),
            ("dtype_code", 2),
            ("dtype_bits", 32),
            ("dtype_lanes", 1),
        )
        integer = ("variable", (("kind", "i32"),))

        def specs(constraint):
            return (integer, ("variable", (*dtype, (constraint, 16))), integer)

        for x, constraint, bit in (
            (aligned, "divisibility", 1),
            (offset, "not_divisible", 0),
        ):
            site, spec, (route, key) = self.build_route(
                [align], (64, x, 32), extra=2, specializations=specs(constraint)
            )
            self.assertEqual(
                route.fields[-1], RouteFieldSpec(1, 0, 0, "ptr_align16", "align16")
            )
            self.assertEqual(key, (15, 2, bit))
            self.assertIsNone(compute_field_code(route.fields[-1], x.data_ptr()))
            self.assertEqual(
                route.residual_key,
                ((("dtype", 1, 2, 32, 1),), ((1, ("variable", dtype)),)),
            )
            self.assertEqual(len(route.residual_guard_attrs), 2)
            for attr in route.residual_guard_attrs:
                for name, value in dtype:
                    self.assertIn(f"{name} = {value}", attr)
                self.assertNotIn("divisibility = 16", attr)
                self.assertNotIn("not_divisible = 16", attr)
            site.function_route_spec = route
            self.assertEqual(route_key_for_capture(site, spec, (64, x, 32)), key)
            other = offset if bit else aligned
            values = (64, other, 32)
            self.assertIsNone(route_key_for_capture(site, spec, values))
            captured = replace(
                spec, specializations=specs("not_divisible" if bit else "divisibility")
            )
            self.assertEqual(
                route_key_for_capture(site, captured, values), (15, 2, 1 - bit)
            )
            changed = replace(captured, tuner_guard=(("dtype", 1, 2, 16, 1),))
            self.assertIsNone(route_key_for_capture(site, changed, values))

    def test_tensor_alignment_opt_out_stays_residual(self):
        x = torch.empty(16)
        pointer = ("variable", (("kind", "!llvm.ptr"), ("divisibility", 16)))
        for flag in ("do_not_specialize", "do_not_specialize_on_alignment"):
            _, _, (route, _) = self.build_route(
                [align],
                (64, x),
                extra=1,
                param_overrides={1: {flag: True}},
                specializations=(("variable", (("kind", "i32"),)), pointer),
            )
            self.assertEqual([f.operand_index for f in route.fields], [0])
            self.assertEqual(route.residual_key[1], ((1, pointer),))

    def test_integer_jit_specialization_options_and_capture(self):
        _, _, (route, _) = self.build_route(
            [align], extra=1, param_overrides={1: {"do_not_specialize": True}}
        )
        self.assertEqual(len(route.fields), 1)
        site, spec, (route, _) = self.build_route([align], extra=1)
        self.assertEqual(route.fields[1].jit_mode, "align16_one")
        site.function_route_spec = route
        one = replace(
            spec,
            specializations=(
                spec.specializations[0],
                ("variable_const", (("kind", "i32"),), 1),
            ),
        )
        self.assertEqual(
            route_key_for_capture(site, one, (64, 1)),
            compute_route_key(route, (64, 1)),
        )
        self.assertIsNone(route_key_for_capture(site, one, (64, 2)))
        excluded = replace(
            spec,
            specializations=(
                spec.specializations[0],
                ("variable", (("kind", "i64"), ("exclude_i32", True))),
            ),
        )
        self.assertIsNone(route_key_for_capture(site, excluded, (64, 64)))

    def test_log_bounds_and_many_fields(self):
        _, _, (route, _) = self.build_route(
            [log, log], param_overrides={1: {"do_not_specialize_on_alignment": True}}
        )
        self.assertEqual([f.jit_mode for f in route.fields], ["align16", "none"])
        self.assertEqual([f.min_value for f in route.fields], [1, 1])
        self.assertEqual([f.max_value for f in route.fields], [(1 << 31) - 1] * 2)
        self.assertEqual(len(self.build_route([log] * 10)[2][1]), 10)

    def test_jit_only_and_exact_field_boundaries(self):
        field = RouteFieldSpec(0, -(1 << 31), (1 << 31) - 1, "jit_only", "align16_one")
        self.assertEqual(
            [compute_field_code(field, v) for v in (1, 17, 32, -16, 0)], [0, 1, 2, 2, 2]
        )
        self.assertIsNone(compute_field_code(field, 1 << 31))
        exact_field = RouteFieldSpec(0, -(1 << 63), -(1 << 63) + 7, "exact", "none")
        self.assertEqual(compute_field_code(exact_field, -(1 << 63) + 7), 7)
        one = FunctionRouteSpec("one", (field,), (), (), (0,))
        self.assertEqual(compute_route_key(one, 1), (0,))
        self.assertEqual(compute_route_key(one, 32), compute_route_key(one, (32,)))

    def test_function_route_requires_symbolically_independent_residual_guards(self):
        names = ("M", "N", "pointer")
        source = tuner(["M", "N"], [align, log])
        param = SimpleNamespace(
            do_not_specialize=False, do_not_specialize_on_alignment=False
        )
        site = SimpleNamespace(
            source_tuner=source, names=names, jit_fn=SimpleNamespace(params=[param] * 3)
        )
        observed = (48, 64, object())
        schema = ArgSchema((0, 1, 2), names, ("!tvm_ffi_abi.int",) * 3, ())
        spec = replace(
            make_spec(),
            tuner_guard=build_tuner_guard(source, names, observed),
            specializations=(("variable", (("kind", "i32"),)),) * 2
            + (("variable", (("kind", "!llvm.ptr"), ("divisibility", 16))),),
        )
        dynamic = SimpleNamespace(owner=SimpleNamespace(name="test.tensor_size"))
        shape_env = ShapeEnv()
        m, n, pointer = [shape_env.create_unbacked_symint() for _ in range(3)]
        graph = torch.fx.Graph()
        fx_operands = [graph.placeholder(name) for name in names]
        for node, value in zip(fx_operands, (m, n, pointer), strict=True):
            node.meta["val"] = value
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            with patch("trident.triton_dispatch.eligible", return_value=True):

                def build():
                    return build_function_route_spec(
                        site,
                        spec,
                        [dynamic] * 3,
                        observed,
                        schema,
                        "unit",
                        fx_operands=fx_operands,
                    )

                self.assertIsNotNone(build())
                for coupled in (m, n, m * pointer):
                    fx_operands[2].meta["val"] = coupled
                    self.assertIsNone(build())

    def test_schema_snapshot_and_launcher_has_no_host_reference(self):
        site = make_site()
        version = site.active_function_version
        original = site.arg_schema
        site.arg_schema = replace(original, dispatch_indices=(1,))
        assert version.schema == original
        assert version.schema != site.arg_schema
        assert {field.name for field in fields(LauncherRecord)} == {
            "body_key",
            "cubin",
            "schema",
            "engine",
            "fn",
            "export_name",
        }

    def test_body_identity_includes_bindings_and_symbolic_grid(self):
        site, spec = make_site(), make_spec()
        key = canonical_body_key(site, spec)
        self.assertTrue(_operand_jit_compatible(spec, 0, "align16", 1))
        self.assertFalse(_operand_jit_compatible(spec, 0, "align16", 2))
        self.assertNotEqual(
            key, canonical_body_key(site, replace(spec, grid=(("const", 2),) * 3))
        )
        self.assertNotEqual(
            key, canonical_body_key(site, replace(spec, cubin=b"other"))
        )
        assert key != canonical_body_key(site, replace(spec, grid=(("arg", 0),) * 3))
        site.arg_schema = replace(site.arg_schema, dispatch_indices=(1,))
        assert key != canonical_body_key(site, spec)

    def test_residual_fallback_does_not_capture_or_set_pending(self):
        gm = TridentGraphModule(lambda x: x)
        launch = Mock(return_value=None)
        entry = Mock()
        entry.__getitem__ = Mock(return_value=launch)
        site = SimpleNamespace(
            fallback_call_count=0,
            function_route_spec=make_site().function_route_spec,
            call_indices=(("x", 0),),
            call_constants={},
            source_tuner=None,
            jit_fn=entry,
            configs=(),
            owner=weakref.ref(gm),
        )
        with patch("trident.triton_dispatch.snapshot") as capture:
            execute_fallback(site, 42, False, 0)
            launch.assert_called_once_with(x=42)
            launch.reset_mock()
            execute_fallback(site, 42, True, False)
            launch.assert_called_once_with(x=42)
            with self.assertRaises(ValueError):
                execute_fallback(site, 42)
        capture.assert_not_called()
        assert gm._pending_dispatch_update is None
        assert site.fallback_call_count == 3

    def test_old_body_new_key_and_idempotent_commit_do_not_compile(self):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        version = site.active_function_version
        record = record_for(site, spec)
        version.routes[(90,)] = record
        version.bodies[record.body_key] = record
        with patch("trident.backend.compile_launcher") as compile_launcher:
            for _ in range(2):
                gm._commit_function_route_update(site, spec, (91,), (91,), ("epoch",))
        compile_launcher.assert_not_called()
        version.installer.assert_called_once_with(91, record.fn)
        assert version.routes == {(90,): record, (91,): record}

    def test_conflict_clears_map_and_disables_future_installs(self):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        version = site.active_function_version
        record = record_for(site, spec)
        version.routes[(90,)] = record
        version.bodies[record.body_key] = record
        with self.assertWarnsRegex(RuntimeWarning, "route conflict"):
            gm._commit_function_route_update(
                site, replace(spec, cubin=b"different"), (90,), (90,), ("epoch",)
            )
        gm._commit_function_route_update(site, spec, (91,), (91,), ("epoch",))
        version.clearer.assert_called_once()
        version.installer.assert_not_called()
        assert version.disabled
        assert version.routes == version.bodies == {}

    def test_commit_discards_when_only_last_word_differs(self):
        gm = TridentGraphModule(lambda x: x)
        site, spec = make_site(("m", "n")), make_spec()
        version = site.active_function_version
        record = record_for(site, spec)
        version.routes[(90, 0)] = record
        version.bodies[record.body_key] = record
        with self.assertWarnsRegex(RuntimeWarning, "classification mismatch"):
            gm._commit_function_route_update(site, spec, (91, 1), (91, 0), ("epoch",))
        version.installer.assert_not_called()
        version.clearer.assert_called_once()
        self.assertTrue(version.disabled)
        self.assertEqual(version.routes, {})
        self.assertEqual(version.bodies, {})

    def test_stale_pending_is_discarded(self):
        gm, site = TridentGraphModule(lambda x: x), make_site()
        with patch("trident.backend.compile_launcher") as compile_launcher:
            gm._commit_function_route_update(site, make_spec(), (91,), (91,), ("old",))
        compile_launcher.assert_not_called()
        site.active_function_version.installer.assert_not_called()

    def check_failed_update_does_not_publish_or_execute_again(self, failure):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        record = record_for(site, spec)
        version = site.active_function_version
        if failure == "install":
            version.installer.side_effect = RuntimeError("install failure")
        with (
            patch(
                "trident.backend.compile_launcher",
                return_value=record,
                side_effect=RuntimeError("compile failure")
                if failure == "compile"
                else None,
            ),
            self.assertWarnsRegex(RuntimeWarning, f"{failure} failure"),
        ):
            gm._commit_function_route_update(site, spec, (91,), (91,), ("epoch",))
        record.fn.assert_not_called()
        assert version.routes == version.bodies == {}

    def test_host_compiles_without_python_source(self):
        namespace = {"__name__": __name__}
        exec("def identity(x): return x", namespace)
        gm = TridentGraphModule(namespace["identity"])
        x = torch.arange(4)
        torch.testing.assert_close(gm(x), x)
        torch.testing.assert_close(gm(x), x)
        self.assertEqual(gm._host_jit_count, 1)

    def test_host_merge_deduplicates_shared_gpu_binary(self):
        gm = TridentGraphModule(lambda x: x)
        with gm.ctx:
            modules = [
                ir.Module.parse(
                    'module { gpu.binary @shared [#gpu.object<#nvvm.target, "">] }'
                )
                for _ in range(2)
            ]
        with (
            patch.object(gm, "_build_dispatcher") as build,
            patch("trident.backend.passmanager.PassManager"),
            patch("trident.backend.ExecutionEngine"),
            patch(
                "trident.backend.runtime.Function",
                SimpleNamespace(__from_mlir_packed_safe_call__=Mock()),
            ),
        ):
            gm.stub_compile(modules)

        combined = build.call_args.args[0]
        self.assertEqual(
            [op.sym_name.value for op in combined.body.operations], ["shared"]
        )

        with gm.ctx:
            conflicting = ir.Module.parse(
                'module { gpu.binary @shared [#gpu.object<#nvvm.target, "other">] }'
            )
        with self.assertRaisesRegex(
            ValueError, r"conflicting gpu\.binary definitions for @shared"
        ):
            gm.stub_compile([modules[0], conflicting])

    @contextmanager
    def compiled_host(self, device=-1, expected_compiles=1):
        gm = TridentGraphModule(lambda x: x)
        source = tuner(["m"], [align])
        source.fn = Mock(spec=triton.JITFunction)
        site = DispatchSite(
            owner=gm,
            host_id=0,
            source_tuner=source,
            jit_fn=source.fn,
            names=("m",),
            configs=(),
            grids=(),
            call_indices=(0,),
            call_constants={},
            fallback_name="fallback",
            fingerprint=policy_fingerprint(source),
            device=device,
            arg_schema=make_site().arg_schema,
            function_route_spec=FunctionRouteSpec(
                "unit",
                (RouteFieldSpec(0, 0, 1024, "align32", "align16"),),
                (),
                (),
                (0,),
            ),
            seed_spec=make_spec(),
            seed_key=(90,),
        )
        gm._dispatch_sites = [site]
        with gm.ctx, ir.Location.unknown():
            gm._sub_modules.append(ir.Module.create())
        install = Mock(return_value=None)
        fake_runtime = SimpleNamespace(**vars(runtime))
        fake_runtime.Function = SimpleNamespace(
            __from_mlir_packed_safe_call__=Mock(
                side_effect=[install, Mock(), Mock(), install, Mock(), Mock()]
            )
        )
        with (
            patch.object(gm, "_build_dispatcher"),
            patch("trident.backend.passmanager.PassManager"),
            patch("trident.backend.ExecutionEngine"),
            patch("trident.backend.runtime", fake_runtime),
            patch(
                "trident.backend.compile_launcher",
                return_value=record_for(site, site.seed_spec),
            ) as compile_launcher,
        ):
            self.assertTrue(site.same_semantic_epoch())
            gm.stub_compile()
            old = site.active_function_version
            self.assertIn(site.seed_key, old.routes)
            yield gm, site, old, install
        self.assertEqual(compile_launcher.call_count, expected_compiles)

    def test_rebuild_rejects_same_length_incompatible_routes(self):
        for change in ("fields", "residual"):
            with (
                self.subTest(change=change),
                self.compiled_host(expected_compiles=2) as (gm, site, old, install),
            ):
                old.routes[(91,)] = record_for(site, site.seed_spec)
                route = site.function_route_spec
                if change == "fields":
                    site.function_route_spec = replace(
                        route, fields=(replace(route.fields[0], max_value=2048),)
                    )
                else:
                    site.function_route_spec = replace(route, residual_key=("changed",))
                gm.stub_compile()
                self.assertEqual(
                    list(site.active_function_version.routes), [site.seed_key]
                )
                self.assertEqual(install.call_count, 2)

    def test_host_rebuild_disables_route_after_policy_change(self):
        with self.compiled_host() as (gm, site, old, install):
            site.source_tuner.strategy = [exact]
            self.assertFalse(site.same_semantic_epoch())
            gm.stub_compile()

        version = site.active_function_version
        self.assertIsNot(version, old)
        self.assertTrue(version.disabled)
        self.assertFalse(version.routes)
        self.assertFalse(version.bodies)
        install.assert_called_once()

    def test_host_rebuild_preserves_routes_on_another_device(self):
        with patch.object(triton.runtime, "driver") as driver:
            driver.active.get_current_device.return_value = 0
            with self.compiled_host(device=0) as (gm, site, old, install):
                learned = record_for(site, replace(site.seed_spec, cubin=b"learned"))
                old.routes[(91,)] = learned
                old.bodies[learned.body_key] = learned
                driver.active.get_current_device.return_value = 1
                self.assertTrue(eligible(site))
                self.assertFalse(site.same_semantic_epoch())
                gm.stub_compile()

        version = site.active_function_version
        self.assertIsNot(version, old)
        self.assertFalse(version.disabled)
        self.assertEqual(version.routes, old.routes)
        self.assertEqual(version.bodies, old.bodies)
        install.assert_any_call(91, learned.fn)

    def test_call_keeps_host_alive_through_pending_commit(self):
        gm = TridentGraphModule(lambda x: x)
        events = []

        class Engine:
            def __init__(self, *args, **kwargs):
                nonlocal old
                old = weakref.ref(self)

            def initialize(self):
                pass

            def raw_lookup(self, symbol):
                return 1

            def __del__(self):
                events.append("destroyed")

        old = None

        def wrap(pointer, keep_alive_object):
            def execute(value):
                gm.executor = gm.compile
                gc.collect()
                assert old() is keep_alive_object
                gm._pending_dispatch_update = (None, None, None)
                return value

            return execute

        def commit(*args):
            gc.collect()
            assert old() is not None
            events.append("committed")

        gm._output_spec = torch.utils._pytree.tree_structure(42)
        fake_runtime = SimpleNamespace(**vars(runtime))
        fake_runtime.Function = SimpleNamespace(__from_mlir_packed_safe_call__=wrap)
        with (
            patch.object(gm, "_build_dispatcher"),
            patch("trident.backend.passmanager.PassManager"),
            patch("trident.backend.ExecutionEngine", Engine),
            patch("trident.backend.runtime", fake_runtime),
        ):
            gm.stub_compile()
        with patch.object(gm, "_commit_dispatch_update", side_effect=commit):
            assert gm(42) == 42
        gc.collect()
        assert events == ["committed", "destroyed"]
        assert gm._pending_dispatch_update is None

    def check_partial_host_initialization_clears_unpublished_map(self, failure):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        site.host_id = 0
        site.function_route_spec = FunctionRouteSpec(
            "unit",
            (RouteFieldSpec(0, 0, 1024, "align32", "align16"),),
            (),
            (),
            (0,),
        )
        site.seed_spec, site.seed_key = spec, (90,)
        site.active_function_version = None
        gm._dispatch_sites = [site]
        engine = Mock()
        engine.raw_lookup.side_effect = [11, 12, 0]
        install = Mock(return_value="failed" if failure == "seed" else None)
        clear = Mock()
        fake_runtime = SimpleNamespace(**vars(runtime))
        fake_runtime.Function = SimpleNamespace(
            __from_mlir_packed_safe_call__=Mock(side_effect=[install, clear])
        )
        with gm.ctx, ir.Location.unknown():
            gm._sub_modules.append(ir.Module.create())
            with (
                patch.object(gm, "_build_dispatcher"),
                patch("trident.backend.passmanager.PassManager"),
                patch("trident.backend.ExecutionEngine", return_value=engine),
                patch("trident.backend.runtime", fake_runtime),
                patch(
                    "trident.backend.compile_launcher",
                    return_value=record_for(site, spec),
                ),
                self.assertRaises((RuntimeError, AssertionError)),
            ):
                gm.stub_compile()
        clear.assert_called_once()
        assert gm._host_jit_count == 0
        assert gm.executor == gm.compile
        assert site.active_function_version is None

    def test_failed_launcher_compile(self):
        self.check_failed_update_does_not_publish_or_execute_again("compile")

    def test_failed_installer(self):
        self.check_failed_update_does_not_publish_or_execute_again("install")

    def test_partial_host_seed_failure(self):
        self.check_partial_host_initialization_clears_unpublished_map("seed")

    def test_partial_host_symbol_failure(self):
        self.check_partial_host_initialization_clears_unpublished_map("symbol")

    def test_retained_init_traceback_does_not_pin_unpublished_engines(self):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        site.host_id = 0
        site.function_route_spec = FunctionRouteSpec(
            "unit",
            (RouteFieldSpec(0, 0, 1024, "align32", "align16"),),
            (),
            (),
            (0,),
        )
        site.seed_spec, site.seed_key = spec, (90,)
        site.active_function_version = None
        gm._dispatch_sites = [site]
        refs, clears = [], []

        class Engine:
            def __init__(self, *args, **kwargs):
                refs.append(weakref.ref(self))

            def initialize(self):
                pass

            def raw_lookup(self, symbol):
                return 1 if "install_" in symbol else 2

        def wrap(pointer, keep_alive_object):
            def invoke(*args):
                assert keep_alive_object is not None
                if pointer == 1:
                    return "seed failed"
                clears.append(True)

            return invoke

        def launcher(*args):
            return LauncherRecord(
                canonical_body_key(site, spec),
                spec.cubin,
                site.arg_schema,
                Engine(),
                lambda: None,
                "launcher",
            )

        fake_runtime = SimpleNamespace(**vars(runtime))
        fake_runtime.Function = SimpleNamespace(__from_mlir_packed_safe_call__=wrap)
        error = None
        with gm.ctx, ir.Location.unknown():
            gm._sub_modules.append(ir.Module.create())
            with (
                patch.object(gm, "_build_dispatcher"),
                patch("trident.backend.passmanager.PassManager"),
                patch("trident.backend.ExecutionEngine", Engine),
                patch("trident.backend.runtime", fake_runtime),
                patch("trident.backend.compile_launcher", launcher),
            ):
                try:
                    gm.stub_compile()
                except RuntimeError as exc:
                    error = exc
        assert error is not None and error.__traceback__ is not None
        gc.collect()
        assert clears == [True]
        assert len(refs) == 2
        assert all(ref() is None for ref in refs)
