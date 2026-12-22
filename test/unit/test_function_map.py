# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""CPU regressions for function route publication, ownership, and fallback."""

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

from trident.backend import TridentGraphModule, install_observation
from trident.core import ir, register_all_dialects
from trident.importer import _known_dtype
from trident.triton_dispatch import (
    ArgSchema,
    DispatchSite,
    policy_fingerprint,
    FunctionRouteSpec,
    IntegerClassification,
    TensorClassification,
    SingletonClassification,
    compute_field_code,
    compute_route_key,
    route_key_for_capture,
    FunctionRouteVersion,
    KernelRecord,
    GridCatalog,
    LayoutCatalog,
    make_launch_layout,
    launch_kind,
    supported_launch,
    KernelLaunchSpec,
    RouteUpdate,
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
            tuple(
                IntegerClassification(i, "align32", 0, 1024, divisibility=16)
                for i in indices
            ),
            (),
            (),
        ),
        device=0,
        kernel_load_count=0,
        names=names,
        seed_spec=replace(make_spec(), specializations=(("constant", 1),) * len(names)),
        configs=(),
        grids=(make_spec().grid,),
        grid_config_kwargs=(),
        source_tuner=None,
        semantic_epoch=lambda: ("epoch",),
        is_eligible_on_current_device=lambda: True,
    )
    site.grid_catalog = GridCatalog(site)
    site.layout_catalog = LayoutCatalog(site)
    site.active_function_version = FunctionRouteVersion(
        site, object(), Mock(return_value=None), Mock(), site.semantic_epoch()
    )
    return site


def make_spec():
    return KernelLaunchSpec(
        tuner_guard=(),
        specializations=(("constant", 1),),
        cubin=b"binary",
        arch=80,
        kernel_name="kernel",
        signature=(),
        constexprs=(),
        grid=(("const", 1),) * 3,
        block=(32, 1, 1),
        shared=0,
    )


def record_for(site, spec):
    return KernelRecord(
        canonical_body_key(site, spec),
        spec.cubin,
        site.arg_schema,
        object(),
        make_launch_layout(site, spec),
        spec.grid,
        object(),
    )


class FunctionMapUnitTest(unittest.TestCase):
    def test_version_keeps_original_host_contract(self):
        site = make_site()
        version = site.active_function_version
        grid = site.seed_spec.grid
        layout = site.layout_catalog.entries[0]
        site.grid_catalog._ids.clear()
        site.layout_catalog.entries = ()
        rebuilt = make_site(("m", "n"))
        site.device = 1
        site.grid_catalog = rebuilt.grid_catalog
        site.layout_catalog = rebuilt.layout_catalog
        site.arg_schema = rebuilt.arg_schema
        site.function_route_spec = rebuilt.function_route_spec

        self.assertEqual(version.device, 0)
        self.assertEqual(version.grid_catalog.resolve_normalized(grid), 0)
        self.assertEqual(version.layout_catalog.resolve(layout), (0, ()))
        self.assertEqual(version.schema.names, ("m",))
        self.assertEqual(len(version.route_spec.fields), 1)

    def build_route(
        self,
        strategies,
        observed=None,
        extra=0,
        param_overrides=None,
        *,
        keys=None,
        specializations=None,
        fixed_indices=frozenset(),
    ):
        names = tuple(f"key_{i}" for i in range(len(strategies) + extra))
        observed = observed or (64,) * len(names)
        source = tuner(keys or list(names[: len(strategies)]), strategies)
        param = SimpleNamespace(
            do_not_specialize=False, do_not_specialize_on_alignment=False
        )
        site = SimpleNamespace(
            fixed_indices=fixed_indices,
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
            else "!tvm_ffi_abi.float"
            if type(value) is float
            else "!tvm_ffi_abi.int"
            for value in observed
        )
        spec = replace(
            make_spec(),
            tuner_guard=build_tuner_guard(source, names, observed, site.fixed_indices),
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
                info = build_function_route_spec(site, spec, dynamic, observed, "unit")
        return site, spec, info

    def test_grid_catalog_preserves_recipes_and_grid_only_slots(self):
        site = make_site()
        one = ("const", 1)
        count = ("operand", 2)
        formula = ("op", "cdiv", count, ("operand", 1))
        grid = (formula, ("operand", 0), one)
        site.names = ("m", "BLOCK")
        site.arg_schema = ArgSchema(
            (0, 2), ("m", "grid_0"), ("!tvm_ffi_abi.int",) * 2, (1,)
        )
        site.configs = tuple(triton.Config({"BLOCK": v}) for v in (16, 16, 32, 64))
        site.grid_config_kwargs = tuple(tuple(c.kwargs.items()) for c in site.configs)
        # At count=1 both divisions and the literal produce one.
        site.grids = (grid, grid, grid, (one, ("operand", 0), one))
        site.seed_spec = replace(
            make_spec(),
            grid=grid,
            specializations=(("constant", 1), ("constant", 16)),
            config_indices=(1,),
        )
        catalog = GridCatalog(site)
        self.assertEqual(catalog.fingerprint, GridCatalog(site).fingerprint)
        self.assertEqual(len(catalog.entries), 3)
        self.assertEqual(
            catalog.entries[0], (("op", "cdiv", count, ("const", 16)), *grid[1:])
        )
        for block, expected in ((16, 0), (32, 1), (128, None)):
            spec = replace(
                site.seed_spec, specializations=(("constant", 1), ("constant", block))
            )
            self.assertEqual(catalog.resolve(grid, spec), expected)
        self.assertEqual(catalog.resolve(site.grids[-1], site.seed_spec), 2)
        self.assertIsNone(catalog.resolve((count, *grid[1:]), site.seed_spec))
        self.assertEqual(make_launch_layout(site, site.seed_spec).params, ())

    def test_layout_catalog_materializes_only_native_parameters(self):
        site = make_site()
        catalog = site.layout_catalog
        seed = make_launch_layout(site, site.seed_spec)
        self.assertEqual(seed.params, ())
        self.assertEqual(seed.guards, ((0, ("constant", 1)),))
        self.assertEqual(catalog.resolve(seed)[0], 0)
        indices = []
        for kind in ("i32", "i64"):
            variable = ("variable", (("kind", kind),))
            spec = replace(site.seed_spec, specializations=(variable,))
            layout = make_launch_layout(site, spec)
            self.assertEqual(layout.params, ((0, variable),))
            abi_id, (slot,) = catalog.resolve(layout)
            self.assertEqual(abi_id, -1)
            self.assertEqual(catalog.candidate_specs[slot], layout.params[0])
            indices.append(slot)
            bound = replace(spec, specializations=(("variable_const", variable[1], 1),))
            self.assertEqual(make_launch_layout(site, bound).params, layout.params)
        self.assertNotEqual(*indices)
        invalid = replace(
            site.seed_spec, specializations=(("variable", (("kind", "f32"),)),)
        )
        with self.assertRaises(ValueError):
            make_launch_layout(site, invalid)

    def test_indexed_scalar_types_and_config_bindings(self):
        site = make_site(("flag", "scale", "n", "BLOCK"))
        site.arg_schema = ArgSchema(
            (0, 1, 2),
            site.names[:3],
            ("!tvm_ffi_abi.bool", "!tvm_ffi_abi.float", "!tvm_ffi_abi.int"),
            (3,),
        )
        site.configs = tuple(triton.Config({"BLOCK": n}) for n in (16, 32))

        def spec(width, block):
            return replace(
                make_spec(),
                config_indices=(3,),
                specializations=(
                    ("variable", (("kind", "i1"),)),
                    ("variable", (("kind", width),)),
                    ("variable", (("kind", "i16"), ("is_unsigned", True))),
                    ("variable_const", (("kind", "i32"),), block),
                ),
            )

        site.seed_spec = spec("f32", 16)
        catalog = LayoutCatalog(site)
        changed = make_launch_layout(site, spec("f64", 32))
        self.assertTrue(dict(changed.params[2][1][1])["is_unsigned"])
        abi, slots = catalog.resolve(changed)
        self.assertEqual(abi, -1)
        selected = [catalog.candidate_specs[i] for i in slots]
        self.assertEqual(
            [dict(s[1])["kind"] for _, s in selected], ["i1", "f64", "i16", "i32"]
        )
        self.assertEqual(selected[-1][0], ("config", 3, 32))
        self.assertIsNone(catalog.resolve(make_launch_layout(site, spec("f64", 64))))

    def test_layout_preserves_tensor_dtype_and_parameter_order(self):
        site = make_site(("x", "n"))
        site.arg_schema = replace(
            site.arg_schema, mlir_types=("!tvm_ffi_abi.tensor", "!tvm_ffi_abi.int")
        )
        pointer = (
            ("kind", "!llvm.ptr"),
            ("dtype_code", 2),
            ("dtype_bits", 32),
            ("dtype_lanes", 1),
        )
        integer = ("variable", (("kind", "i32"),))
        site.seed_spec = replace(
            make_spec(),
            specializations=(("variable", pointer + (("divisibility", 16),)), integer),
        )
        catalog = LayoutCatalog(site)
        layout = make_launch_layout(site, site.seed_spec)
        self.assertEqual(layout.params, ((0, ("variable", pointer)), (1, integer)))
        unaligned = replace(
            site.seed_spec,
            specializations=(("variable", pointer + (("not_divisible", 16),)), integer),
        )
        self.assertEqual(make_launch_layout(site, unaligned), layout)
        changed = replace(
            site.seed_spec,
            specializations=(
                ("variable", pointer[:2] + (("dtype_bits", 16), pointer[-1])),
                integer,
            ),
        )
        other = make_launch_layout(site, changed)
        self.assertNotEqual(layout, other)
        self.assertIsNotNone(catalog.resolve(other))

    def test_unsupported_metadata_and_unknown_grid_are_rejected_before_load(self):
        site = make_site()
        version = site.active_function_version
        with patch("trident.backend.runtime.get_global_func") as lookup:
            for field in ("requires_scratch", "launch_cooperative_grid", "launch_pdl"):
                spec = replace(site.seed_spec, **{field: True})
                self.assertFalse(supported_launch(spec))
                with self.assertRaises(ValueError):
                    install_observation(version, (90,), spec)
            with self.assertRaises(ValueError):
                install_observation(
                    version, (90,), replace(site.seed_spec, grid=(("const", 7),) * 3)
                )
            lookup.assert_not_called()
        version.installer.assert_not_called()
        self.assertFalse(version.resources)
        clustered = replace(site.seed_spec, num_ctas=2)
        self.assertEqual(launch_kind(clustered), 1)
        self.assertEqual(canonical_body_key(site, clustered).cluster, (2, 1, 1))

    def test_resources_are_version_local_and_verified(self):
        with self.compiled_host() as (gm, site, old, install):
            spec = replace(site.seed_spec, block=(64, 1, 1))
            install_observation(old, (91,), spec)
            self.assertEqual(len(old.bodies), 2)
            self.assertEqual(len(old.resources), 1)
            self.assertIs(
                old.routes[(90,)].kernel_entry, old.routes[(91,)].kernel_entry
            )
            self.assertEqual(gm._kernel_load_count, 1)
            # Simulate two distinct byte strings with the same length and digest.
            collision = replace(spec, block=(128, 1, 1), cubin=b"BINARY")
            forged = replace(
                canonical_body_key(site, collision),
                cubin_sha256=old.routes[(90,)].body_key.cubin_sha256,
            )
            with (
                patch("trident.backend.canonical_body_key", return_value=forged),
                self.assertRaisesRegex(RuntimeError, "collision"),
            ):
                install_observation(old, (92,), collision)
            self.assertEqual(install.call_count, 2)
            self.assertNotIn((92,), old.routes)
            old.invalidate()
            self.assertFalse(old.resources)
            self.assertFalse(old.bodies)
            self.assertFalse(old.routes)

    def test_replay_remaps_grid_and_abi_without_loading(self):
        with self.compiled_host() as (gm, site, old, install):
            original = old.routes[site.seed_key]
            site.configs = (triton.Config({"BLOCK": 32}), triton.Config({"BLOCK": 64}))
            site.grid_config_kwargs = tuple(
                tuple(c.kwargs.items()) for c in site.configs
            )
            site.grids = ((("const", 2),) * 3, site.seed_spec.grid)
            site.seed_spec = replace(
                site.seed_spec, specializations=(("variable", (("kind", "i32"),)),)
            )
            site.grid_catalog = GridCatalog(site)
            site.layout_catalog = LayoutCatalog(site)
            with patch(
                "trident.backend.runtime.get_global_func",
                return_value=Mock(return_value=object()),
            ) as lookup:
                gm.stub_compile()
            lookup.assert_called_once_with("trident.runtime.make_launch_record")
            args = lookup.return_value.call_args.args
            self.assertEqual(args[1:3], (1, -1))
            self.assertEqual(args[7], ())
            replay = site.active_function_version.routes[site.seed_key]
            self.assertIs(original.kernel_entry, replay.kernel_entry)
            self.assertIsNot(original.payload, replay.payload)
            install.assert_called_with(*site.seed_key, replay.payload)

    def test_function_route_attribute_and_site_names(self):
        ctx = ir.Context()
        register_all_dialects(ctx)
        with ctx, ir.Location.unknown(ctx):
            route = FunctionRouteSpec(
                "site-name",
                (IntegerClassification(0, "align32", 0, 1024, divisibility=16),),
                (),
                (),
            )
            self.assertEqual(route.sanitized_site, "encoded.736974652d6e616d65")
            attr = str(function_route_attr(route))
            self.assertIn("#tvm_ffi_api.integer_classification", attr)
            self.assertIn('bucket = "align32"', attr)
            self.assertIn("divisibility = 16", attr)
            with self.assertRaises(ir.MLIRError):
                ir.Attribute.parse(attr[:-1] + ", residual_guards = []>")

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
        self.assertEqual(route.fields[1].bucket, "none")

    def test_non_tuner_alignment_opt_out(self):
        site, spec, (route, key) = self.build_route(
            [align],
            extra=1,
            param_overrides={1: {"do_not_specialize_on_alignment": True}},
        )
        self.assertEqual([f.operand_index for f in route.fields], [0, 1])
        self.assertEqual(
            (route.fields[1].specialize_one, route.fields[1].divisibility), (True, 1)
        )
        site.function_route_spec = route
        self.assertEqual(route_key_for_capture(site, spec, (64, 64)), key)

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

    def test_bmm_five_keys_and_four_jit_guards_classify_each_operand_once(self):
        from itertools import product

        site, spec, (route, _) = self.build_route(
            [log] * 3 + [align] * 2, (1, 64, 64, 64, 64, 64, 1, 64, 1), extra=4
        )
        self.assertEqual(len(route.fields), 9)
        self.assertEqual([f.bucket for f in route.fields[5:]], ["none"] * 4)
        self.assertEqual(len(set(f.operand_index for f in route.fields)), 9)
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
        self.assertEqual(
            route.fields[1], IntegerClassification(1, "exact", lo, hi, divisibility=16)
        )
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
        self.assertEqual(route.fields, (IntegerClassification(0, "exact", -128, 127),))
        self.assertEqual(key, (0,))

    def test_dtype_sources(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        aten = torch.ops.aten
        known = set()
        for target, args, kwargs in (
            (aten.empty.memory_format, ([4],), {"dtype": torch.float32}),
            (aten.to.dtype, (x, torch.float16), {}),
            (aten._to_copy.default, (x,), {"dtype": torch.float16}),
        ):
            self.assertTrue(
                _known_dtype(graph.call_function(target, args, kwargs), known)
            )
        for target, rest in (
            (aten.empty_like.default, ()),
            (aten.new_empty.default, ([4],)),
            (aten.clone.default, ()),
            (aten.reshape.default, ([2, 2],)),
            (aten.view.default, ([4],)),
            (aten.transpose.int, (0, 1)),
            (aten.contiguous.default, ()),
        ):
            node = graph.call_function(target, (x, *rest))
            self.assertFalse(_known_dtype(node, set()))
            self.assertTrue(_known_dtype(node, {x}))
        self.assertFalse(
            _known_dtype(graph.call_function(aten.view.dtype, (x, torch.int32)), {x})
        )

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
                route.fields[-1],
                TensorClassification(1, include_dtype=True, divisibility=16),
            )
            dtype_word = 2 | (32 << 8) | (1 << 16)
            self.assertEqual(key, (15, 2, 2 * dtype_word + bit))
            self.assertIsNone(compute_field_code(route.fields[-1], x.data_ptr()))
            self.assertNotIn(("dtype", 1, 2, 32, 1), route.fixed_contract)
            fixed_site, fixed_spec, (fixed, words) = self.build_route(
                [align],
                (64, x, 32),
                extra=2,
                specializations=specs(constraint),
                fixed_indices=frozenset({1}),
            )
            self.assertEqual(fixed.fields[-1], TensorClassification(1, divisibility=16))
            self.assertIn(("dtype", 1, 2, 32, 1), fixed.fixed_contract)
            self.assertEqual(words, (15, 2, bit))
            self.assertEqual(fixed_spec.tuner_guard, (("int_range", 0, 33, 64),))
            fixed_site.function_route_spec = fixed
            self.assertEqual(
                route_key_for_capture(fixed_site, fixed_spec, (64, x, 32)), words
            )
            half = torch.empty(16, dtype=torch.float16)
            self.assertEqual(
                compute_route_key(route, (64, half, 32)),
                (15, 2, 2 * (2 | (16 << 8) | (1 << 16)) + 1),
            )
            self.assertIsNone(
                route_key_for_capture(fixed_site, fixed_spec, (64, half, 32))
            )
            site.function_route_spec = route
            self.assertEqual(route_key_for_capture(site, spec, (64, x, 32)), key)
            other = offset if bit else aligned
            values = (64, other, 32)
            self.assertIsNone(route_key_for_capture(site, spec, values))
            captured = replace(
                spec, specializations=specs("not_divisible" if bit else "divisibility")
            )
            self.assertEqual(
                route_key_for_capture(site, captured, values),
                (15, 2, 2 * dtype_word + 1 - bit),
            )
            changed = replace(captured, tuner_guard=(("dtype", 1, 2, 16, 1),))
            self.assertIsNone(route_key_for_capture(site, changed, values))

    def test_tensor_alignment_opt_out(self):
        x = torch.empty(16)
        pointer = ("variable", (("kind", "!llvm.ptr"),))
        for flag in ("do_not_specialize", "do_not_specialize_on_alignment"):
            _, _, (route, _) = self.build_route(
                [align],
                (64, x),
                extra=1,
                param_overrides={1: {flag: True}},
                specializations=(("variable", (("kind", "i32"),)), pointer),
            )
            self.assertEqual(
                route.fields[-1], TensorClassification(1, include_dtype=True)
            )
            _, spec, (route, words) = self.build_route(
                [],
                (x, None),
                extra=2,
                param_overrides={0: {flag: True}},
                specializations=(pointer, ("constant", None)),
                fixed_indices={0, 1},
            )
            self.assertEqual(spec.tuner_guard, ())
            self.assertEqual(route.fields, (SingletonClassification(0),))
            self.assertEqual(words, (0,))
            self.assertIn(
                ("constant", 1, None, ("constant", None)), route.fixed_contract
            )

    def test_integer_jit_specialization_options_and_capture(self):
        _, _, (route, _) = self.build_route(
            [align], extra=1, param_overrides={1: {"do_not_specialize": True}}
        )
        self.assertEqual(
            (route.fields[1].specialize_one, route.fields[1].divisibility), (False, 1)
        )
        self.assertIsNone(compute_route_key(route, (64, 1 << 31)))
        site, spec, (route, _) = self.build_route([align], extra=1)
        self.assertEqual(
            (route.fields[1].specialize_one, route.fields[1].divisibility), (True, 16)
        )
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

    def test_nan_uses_float_abi_without_literal_equality(self):
        observed = (float("nan"),)

        def build(indices):
            return self.build_route(
                [],
                observed,
                extra=1,
                specializations=(("variable", (("kind", "f32"),)),),
                fixed_indices=indices,
            )

        site, spec, (route, key) = build(frozenset())
        site.function_route_spec = route
        self.assertEqual(route_key_for_capture(site, spec, (float("nan"),)), key)
        self.assertIsNone(build(frozenset({0}))[2])

    def test_constant_tuner_and_dynamic_stride(self):
        _, _, (route, words) = self.build_route(
            [align], (64, 1), extra=1, fixed_indices={0, 1}
        )
        self.assertEqual(route.fields, (SingletonClassification(0),))
        self.assertEqual(words, (0,))
        _, _, (route, words) = self.build_route(
            [align],
            (64, 1),
            extra=1,
            fixed_indices={0},
            specializations=(("variable", (("kind", "i32"),)), ("constant", 1)),
        )
        self.assertEqual([f.bucket for f in route.fields], ["none"])
        self.assertEqual(words, (0,))
        self.assertEqual(compute_route_key(route, (64, 2)), (1,))
        self.assertEqual(compute_route_key(route, (64, 16)), (2,))

    def test_integer_width_changes_only_for_inferred_abi(self):
        lo, hi = -(1 << 31), (1 << 31) - 1
        for annotation, variable in (("", True), ("i32", False)):
            _, _, (route, _) = self.build_route(
                [align],
                extra=1,
                param_overrides={1: {"annotation_type": annotation}},
            )
            field = route.fields[1]
            self.assertEqual(field.abi_class, variable)
            for value in (lo - 1, lo, hi, hi + 1):
                word = compute_field_code(field, value)
                if lo <= value <= hi:
                    self.assertLess(word, 3)
                elif variable:
                    self.assertGreaterEqual(word, 3)
                else:
                    self.assertIsNone(word)

    def test_log_bounds_and_many_fields(self):
        _, _, (route, _) = self.build_route(
            [log, log], param_overrides={1: {"do_not_specialize_on_alignment": True}}
        )
        self.assertEqual(
            [(f.specialize_one, f.divisibility) for f in route.fields],
            [(False, 16), (False, 1)],
        )
        self.assertEqual([f.min_value for f in route.fields], [1, 1])
        self.assertEqual([f.max_value for f in route.fields], [(1 << 31) - 1] * 2)
        self.assertEqual(len(self.build_route([log] * 10)[2][1]), 10)

    def test_unbucketed_and_exact_field_boundaries(self):
        field = IntegerClassification(
            0, "none", -(1 << 31), (1 << 31) - 1, specialize_one=True, divisibility=16
        )
        self.assertEqual(
            [compute_field_code(field, v) for v in (1, 17, 32, -16, 0)], [0, 1, 2, 2, 2]
        )
        self.assertIsNone(compute_field_code(field, 1 << 31))
        exact_field = IntegerClassification(0, "exact", -(1 << 63), -(1 << 63) + 7)
        self.assertEqual(compute_field_code(exact_field, -(1 << 63) + 7), 7)
        one = FunctionRouteSpec("one", (field,), (), ())
        self.assertEqual(compute_route_key(one, 1), (0,))
        self.assertEqual(compute_route_key(one, 32), compute_route_key(one, (32,)))

    def test_unknown_dtype_requires_tensor_descriptor(self):
        fixed_indices = frozenset()
        names = ("M", "N", "pointer")
        source = tuner(["M", "N"], [align, log])
        param = SimpleNamespace(
            do_not_specialize=False, do_not_specialize_on_alignment=False
        )
        site = SimpleNamespace(
            fixed_indices=fixed_indices,
            source_tuner=source,
            names=names,
            jit_fn=SimpleNamespace(params=[param] * 3),
        )
        observed = (48, 64, torch.empty(4))
        spec = replace(
            make_spec(),
            tuner_guard=build_tuner_guard(source, names, observed, site.fixed_indices),
            specializations=(("variable", (("kind", "i32"),)),) * 2
            + (("variable", (("kind", "!llvm.ptr"), ("divisibility", 16))),),
        )
        dynamic = SimpleNamespace(type="!tvm_ffi_abi.int")
        descriptor = SimpleNamespace(type="!llvm.ptr")
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            with patch("trident.triton_dispatch.eligible", return_value=True):

                def build():
                    return build_function_route_spec(
                        site,
                        spec,
                        [dynamic, dynamic, descriptor],
                        observed,
                        "unit",
                    )

                self.assertIsNone(build())
                descriptor.type = "!tvm_ffi_api.tensor"
                route, _ = build()
                self.assertEqual(
                    route.fields[-1],
                    TensorClassification(2, include_dtype=True, divisibility=16),
                )

    def test_schema_snapshot_and_kernel_record_has_no_host_reference(self):
        site = make_site()
        version = site.active_function_version
        original = site.arg_schema
        site.arg_schema = replace(original, dispatch_indices=(1,))
        assert version.schema == original
        assert version.schema != site.arg_schema
        assert {field.name for field in fields(KernelRecord)} == {
            "body_key",
            "cubin",
            "schema",
            "payload",
            "layout",
            "grid",
            "kernel_entry",
        }

    def test_body_identity_includes_bindings_and_symbolic_grid(self):
        site, spec = make_site(), make_spec()
        key = canonical_body_key(site, spec)
        self.assertTrue(_operand_jit_compatible(spec, 0, 1))
        self.assertFalse(_operand_jit_compatible(spec, 0, 2))
        self.assertNotEqual(
            key, canonical_body_key(site, replace(spec, grid=(("const", 2),) * 3))
        )
        self.assertNotEqual(
            key, canonical_body_key(site, replace(spec, cubin=b"other"))
        )
        assert key != canonical_body_key(site, replace(spec, grid=(("arg", 0),) * 3))
        site.arg_schema = replace(site.arg_schema, dispatch_indices=(1,))
        assert key != canonical_body_key(site, spec)

    def test_nonlearning_fallback_does_not_capture_or_set_pending(self):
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
        with patch("trident.triton_dispatch.resolve_kernel_spec") as capture:
            self.assertIsNone(execute_fallback(site, 42, False, 0))
            launch.assert_called_once_with(x=42)
            launch.reset_mock()
            self.assertIsNone(execute_fallback(site, 42, True, False))
            launch.assert_called_once_with(x=42)
            with self.assertRaises(ValueError):
                execute_fallback(site, 42)
        capture.assert_not_called()
        assert gm._pending_dispatch_update is None
        assert site.fallback_call_count == 3

    def test_missing_observed_key_reaches_delayed_commit(self):
        gm = TridentGraphModule(lambda x: x)
        site = make_site()
        site.fallback_call_count = 0
        site.call_indices = (("m", 0),)
        site.call_constants = {}
        site.jit_fn = Mock()
        site.jit_fn.__getitem__ = Mock(return_value=Mock(return_value=None))
        with (
            patch(
                "trident.triton_dispatch.resolve_kernel_spec",
                return_value=site.seed_spec,
            ),
            patch("trident.triton_dispatch.route_key_for_capture", return_value=None),
        ):
            update = execute_fallback(site, 42, True, 91)
        self.assertEqual(
            update, RouteUpdate(site, site.seed_spec, None, (91,), ("epoch",))
        )
        with self.assertWarnsRegex(RuntimeWarning, "classification mismatch"):
            gm._commit_function_route_update(update)
        self.assertTrue(site.active_function_version.disabled)

    def test_old_body_new_key_and_idempotent_commit_do_not_compile(self):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        version = site.active_function_version
        record = record_for(site, spec)
        version.routes[(90,)] = record
        version.bodies[record.body_key] = record
        with patch("trident.backend.runtime.get_global_func") as lookup:
            for _ in range(2):
                gm._commit_function_route_update(
                    RouteUpdate(site, spec, (91,), (91,), ("epoch",))
                )
        lookup.assert_not_called()
        version.installer.assert_called_once_with(91, record.payload)
        assert version.routes == {(90,): record, (91,): record}

    def test_conflict_clears_map_and_disables_future_installs(self):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        version = site.active_function_version
        record = record_for(site, spec)
        version.routes[(90,)] = record
        version.bodies[record.body_key] = record
        with self.assertWarnsRegex(RuntimeWarning, "route conflict"):
            gm._commit_function_route_update(
                RouteUpdate(
                    site, replace(spec, cubin=b"different"), (90,), (90,), ("epoch",)
                )
            )
        gm._commit_function_route_update(
            RouteUpdate(site, spec, (91,), (91,), ("epoch",))
        )
        version.clearer.assert_called_once()
        version.installer.assert_not_called()
        assert version.disabled
        assert version.routes == version.bodies == {}

    def test_commit_discards_when_only_last_word_differs(self):
        gm = TridentGraphModule(lambda x: x)
        site = make_site(("m", "n"))
        spec = site.seed_spec
        version = site.active_function_version
        record = record_for(site, spec)
        version.routes[(90, 0)] = record
        version.bodies[record.body_key] = record
        with self.assertWarnsRegex(RuntimeWarning, "classification mismatch"):
            gm._commit_function_route_update(
                RouteUpdate(site, spec, (91, 1), (91, 0), ("epoch",))
            )
        version.installer.assert_not_called()
        version.clearer.assert_called_once()
        self.assertTrue(version.disabled)
        self.assertEqual(version.routes, {})
        self.assertEqual(version.bodies, {})

    def test_stale_pending_is_discarded(self):
        gm, site = TridentGraphModule(lambda x: x), make_site()
        with patch("trident.backend.prepare_record") as prepare_record:
            gm._commit_function_route_update(
                RouteUpdate(site, make_spec(), (91,), (91,), ("old",))
            )
        prepare_record.assert_not_called()
        site.active_function_version.installer.assert_not_called()

    def check_failed_update_does_not_publish_or_execute_again(self, failure):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        record = record_for(site, spec)
        version = site.active_function_version
        if failure == "install":
            version.installer.side_effect = RuntimeError("install failure")
        with (
            patch(
                "trident.backend.prepare_record",
                return_value=record,
                side_effect=RuntimeError("preparation failure")
                if failure == "preparation"
                else None,
            ),
            self.assertWarnsRegex(RuntimeWarning, f"{failure} failure"),
        ):
            gm._commit_function_route_update(
                RouteUpdate(site, spec, (91,), (91,), ("epoch",))
            )
        assert version.resources == {}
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
    def compiled_host(self, device=-1, expected_loads=1):
        gm = TridentGraphModule(lambda x: x)
        source = tuner(["m"], [align])
        source.fn = Mock(spec=triton.JITFunction)
        site = DispatchSite(
            owner=weakref.ref(gm),
            host_id=0,
            source_tuner=source,
            jit_fn=source.fn,
            names=("m",),
            configs=(),
            grids=(make_spec().grid,),
            call_indices=(0,),
            call_constants={},
            fallback_name="fallback",
            fingerprint=policy_fingerprint(source),
            device=device,
            arg_schema=make_site().arg_schema,
            function_route_spec=FunctionRouteSpec(
                "unit",
                (IntegerClassification(0, "align32", 0, 1024, divisibility=16),),
                (),
                (),
            ),
            seed_spec=make_spec(),
            seed_key=(90,),
        )
        site.grid_catalog = GridCatalog(site)
        site.layout_catalog = LayoutCatalog(site)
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
        load = Mock(side_effect=lambda *args: object())
        fake_runtime.get_global_func = {
            "trident.runtime.load_kernel_entry": load,
            "trident.runtime.make_launch_record": Mock(
                side_effect=lambda *args: object()
            ),
        }.__getitem__
        with (
            patch.object(gm, "_build_dispatcher"),
            patch("trident.backend.passmanager.PassManager"),
            patch("trident.backend.ExecutionEngine"),
            patch("trident.backend.runtime", fake_runtime),
        ):
            self.assertTrue(site.is_eligible_on_current_device())
            gm.stub_compile()
            old = site.active_function_version
            self.assertIn(site.seed_key, old.routes)
            yield gm, site, old, install
        self.assertEqual(load.call_count, expected_loads)

    def test_rebuild_rejects_same_length_incompatible_routes(self):
        for change in ("fields", "contract", "binding", "bounds"):
            with (
                self.subTest(change=change),
                self.compiled_host(expected_loads=2) as (gm, site, old, install),
            ):
                old.routes[(91,)] = record_for(site, site.seed_spec)
                route = site.function_route_spec
                if change == "fields":
                    site.function_route_spec = replace(
                        route, fields=(replace(route.fields[0], max_value=2048),)
                    )
                elif change == "bounds":
                    site.function_route_spec = replace(
                        route, fields=(replace(route.fields[0], lower_proven=True),)
                    )
                elif change == "binding":
                    site.function_route_spec = replace(
                        route, binding_rules=("changed",)
                    )
                else:
                    site.function_route_spec = replace(
                        route, fixed_contract=("changed",)
                    )
                gm.stub_compile()
                self.assertEqual(
                    list(site.active_function_version.routes), [site.seed_key]
                )
                self.assertEqual(install.call_count, 2)

    def test_host_rebuild_disables_route_after_policy_change(self):
        with self.compiled_host() as (gm, site, old, install):
            site.source_tuner.strategy = [exact]
            self.assertFalse(site.is_eligible_on_current_device())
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
                self.assertFalse(site.is_eligible_on_current_device())
                gm.stub_compile()

        version = site.active_function_version
        self.assertIsNot(version, old)
        self.assertFalse(version.disabled)
        self.assertEqual(version.routes, old.routes)
        self.assertEqual(version.bodies, old.bodies)
        install.assert_any_call(91, learned.payload)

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
                gm._pending_dispatch_update = Mock(spec=RouteUpdate)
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
        with patch.object(gm, "_commit_function_route_update", side_effect=commit):
            assert gm(42) == 42
        gc.collect()
        assert events == ["committed", "destroyed"]
        assert gm._pending_dispatch_update is None

    def check_partial_host_initialization_clears_unpublished_map(self, failure):
        gm, site, spec = TridentGraphModule(lambda x: x), make_site(), make_spec()
        site.host_id = 0
        site.function_route_spec = FunctionRouteSpec(
            "unit",
            (IntegerClassification(0, "align32", 0, 1024, divisibility=16),),
            (),
            (),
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
                    "trident.backend.prepare_record",
                    return_value=record_for(site, spec),
                ),
                self.assertRaises((RuntimeError, AssertionError)),
            ):
                gm.stub_compile()
        clear.assert_called_once()
        assert gm._host_jit_count == 0
        assert gm.executor == gm.compile
        assert site.active_function_version is None

    def test_failed_record_preparation(self):
        self.check_failed_update_does_not_publish_or_execute_again("preparation")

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
            (IntegerClassification(0, "align32", 0, 1024, divisibility=16),),
            (),
            (),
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
                patch(
                    "trident.backend.prepare_record",
                    return_value=record_for(site, spec),
                ),
            ):
                try:
                    gm.stub_compile()
                except RuntimeError as exc:
                    error = exc
        assert error is not None and error.__traceback__ is not None
        gc.collect()
        assert clears == [True]
        assert len(refs) == 1
        assert all(ref() is None for ref in refs)
