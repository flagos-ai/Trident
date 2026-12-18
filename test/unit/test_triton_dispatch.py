# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Pure guard recipes, symbolic grids, and controlled callback lifetimes."""

import gc
import operator
import threading
import unittest
import weakref
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
import tvm_ffi as runtime
from trident.core import ir, register_all_dialects
from trident.triton_dispatch import (
    DispatchSite,
    build_grid_expr,
    build_jit_guard,
    build_tuner_guard,
    capture_triton_tuners,
    clause_attr,
    _SOURCE_TUNERS,
    eligible,
    emit_grid_expr,
    eval_grid_expr,
    policy_fingerprint,
    register_fallback,
    specialization_attr,
)


@triton.jit
def annotated_int_kernel(x: tl.int32):
    pass


def exact(x):
    return x


def log(x):
    return 1 << (x - 1).bit_length()


def align(x):
    return 0 if x == 0 else log(x) if x <= 32 else (x + 31) // 32 * 32


def tuner(keys, strategies):
    return SimpleNamespace(
        keys=keys,
        strategy=strategies,
        _strategy_table={"default": exact, "log": log, "align32": align},
        configs=[],
        early_config_prune=None,
        perf_model=None,
    )


class TritonDispatchUnitTest(unittest.TestCase):
    def test_buckets_cross_check(self):
        for strategy in (exact, log, align):
            source = tuner(["stride_am"], [strategy])
            for value in ([0] if strategy is align else []) + [
                1,
                16,
                17,
                31,
                32,
                33,
                48,
                64,
                65,
            ]:
                _, idx, lower, upper = build_tuner_guard(
                    source, ["stride_am"], [value]
                )[0]
                self.assertEqual(idx, 0)
                for candidate in range(0 if strategy is align else 1, 100):
                    self.assertEqual(
                        lower <= candidate <= upper,
                        strategy(candidate) == strategy(value),
                    )

    def test_mixed_keys_and_dtypes(self):
        source = tuner(["stride_bk", "M", "K"], [align, log, exact])
        names = ["A", "M", "Output", "stride_bk", "K", "bias"]
        values = [
            torch.empty(1, dtype=torch.float16),
            17,
            torch.empty(1, dtype=torch.float32),
            48,
            16,
            None,
        ]
        guards = build_tuner_guard(source, names, values)
        self.assertEqual(
            guards[:3],
            (
                ("int_range", 3, 33, 64),
                ("int_range", 1, 17, 32),
                ("int_range", 4, 16, 16),
            ),
        )
        self.assertEqual([g[1] for g in guards if g[0] == "dtype"], [0, 2])
        self.assertEqual(guards[-1], ("const", 5, None))

    def test_exact_degradation_and_callable_identity(self):
        def align32_strategy(value):
            return value // 100

        source = tuner(["N"], [align32_strategy])
        self.assertEqual(
            build_tuner_guard(source, ["N"], [48]), (("int_range", 0, 48, 48),)
        )
        source.strategy = [align]
        source.early_config_prune = object()
        self.assertEqual(
            build_tuner_guard(source, ["N"], [48]), (("int_range", 0, 48, 48),)
        )
        source.early_config_prune = None
        for value in (-5, -1, 0):
            self.assertEqual(
                build_tuner_guard(source, ["N"], [value]),
                (("int_range", 0, value, value),),
            )
        with self.assertRaises(ValueError):
            build_tuner_guard(source, ["N"], [1 << 63])

    def test_signed_grid_semantics_and_emission(self):
        for a in range(-25, 26):
            for b in (-7, -3, 2, 8):
                operands = [a, b]
                lhs, rhs = ("operand", 0), ("operand", 1)
                self.assertEqual(
                    eval_grid_expr(("op", "floordiv", lhs, rhs), operands), a // b
                )
                self.assertEqual(
                    eval_grid_expr(("op", "mod", lhs, rhs), operands), a % b
                )
                self.assertEqual(
                    eval_grid_expr(("op", "cdiv", lhs, rhs), operands), -(-a // b)
                )
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            with ir.Location.unknown(), ir.InsertionPoint(ir.Module.create().body):
                value = emit_grid_expr(
                    ("op", "floordiv", ("const", -7), ("const", 3)), []
                )
                self.assertEqual(value.owner.name, "arith.floordivsi")

    def test_fx_recipe_includes_scalar_leaves(self):
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        a = graph.call_function(operator.add, (x, 15))
        b = graph.call_function(operator.floordiv, (a, 16))
        operands = []
        recipe = build_grid_expr(b, operands)
        self.assertEqual(operands, [x])
        self.assertEqual(eval_grid_expr(recipe, [49]), 4)

    def test_jit_specialization_classes(self):
        param = SimpleNamespace(
            do_not_specialize=False,
            do_not_specialize_on_alignment=False,
            annotation_type="",
        )
        fn = SimpleNamespace(params=[param])
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            generic = build_jit_guard(fn, [("i32", "")], [49])[0]
            attr = str(specialization_attr(generic))
            self.assertIn("exclude_one = true", attr)
            self.assertIn("not_divisible = 16", attr)
            wide = build_jit_guard(fn, [("i64", "")], [(1 << 40) + 1])[0]
            self.assertIn("exclude_i32 = true", str(specialization_attr(wide)))
            param.do_not_specialize = True
            plain = str(
                specialization_attr(build_jit_guard(fn, [("i32", None)], [1])[0])
            )
            self.assertNotIn("exclude_one", plain)
            self.assertNotIn("not_divisible", plain)
            self.assertIn("unit", str(specialization_attr(("constant", None))))

    def test_annotated_integer_specializations(self):
        self.assertEqual(annotated_int_kernel.params[0].annotation_type, "i32")
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            for descriptor, value, required in (
                (1, 1, "int_range_guard<lower = 1, upper = 1>"),
                (7, 7, "int_range_guard<lower = 7, upper = 7>"),
                ("D", 16, "divisibility = 16"),
                ("", 3, "exclude_one = true, not_divisible = 16"),
                (None, 1, "variable_specialization<kind = i32>"),
            ):
                with self.subTest(descriptor=descriptor):
                    specs = build_jit_guard(
                        annotated_int_kernel, [("i32", descriptor)], [value]
                    )
                    attr = str(specialization_attr(specs[0]))
                    self.assertIn("variable_specialization<kind = i32", attr)
                    clause = clause_attr(
                        SimpleNamespace(
                            tuner_guard=(), specializations=specs, config_indices=()
                        )
                    )
                    self.assertIn(required, str(clause))
                    if isinstance(descriptor, int):
                        self.assertEqual(specs[0][0], "variable_const")
                        self.assertEqual(len(clause), 2)
                        self.assertNotIn("exclude_one", attr)
                        self.assertNotIn("not_divisible", attr)
                    else:
                        self.assertEqual(len(clause), 1)

    def test_jit_guard_rejects_contradictory_integer_classes(self):
        for descriptor, value in (("", 1), ("", 16), ("D", 3)):
            with self.subTest(descriptor=descriptor, value=value):
                with self.assertRaises(AssertionError):
                    build_jit_guard(
                        annotated_int_kernel, [("i32", descriptor)], [value]
                    )

    def test_pointer_annotations_and_integer_widths(self):
        param = SimpleNamespace(
            do_not_specialize=False,
            do_not_specialize_on_alignment=False,
            annotation_type="",
        )
        fn = SimpleNamespace(params=[param])
        tensor = torch.empty(1, dtype=torch.float16)
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            for descriptor, required in (
                ("D", "divisibility = 16"),
                ("", "not_divisible = 16"),
            ):
                text = str(
                    specialization_attr(
                        build_jit_guard(fn, [("*fp16", descriptor)], [tensor])[0]
                    )
                )
                self.assertIn(required, text)
                self.assertIn("dtype_bits = 16", text)
            text = str(
                specialization_attr(build_jit_guard(fn, [("*fp16", None)], [tensor])[0])
            )
            self.assertNotIn("divisible", text)
            self.assertNotIn("divisibility", text)
            param.do_not_specialize_on_alignment = True
            for kind in ("i16", "i32", "u32", "i64"):
                param.annotation_type = kind
                text = str(
                    specialization_attr(build_jit_guard(fn, [(kind, "")], [49])[0])
                )
                self.assertNotIn("exclude_i32", text)
                self.assertEqual("is_unsigned = true" in text, kind.startswith("u"))
            text = str(
                specialization_attr(build_jit_guard(fn, [("u1", None)], [True])[0])
            )
            self.assertNotIn("exclude_one", text)

    def test_callback_baseexception_and_lifetime(self):
        class Owner:
            pass

        class Entry:
            def __getitem__(self, grid):
                def launch(**kwargs):
                    raise KeyboardInterrupt("callback interruption")

                return launch

        owner = Owner()
        site = DispatchSite(
            weakref.ref(owner),
            0,
            Entry(),
            None,
            (),
            (),
            ((("const", 1),) * 3,),
            (),
            {},
            "trident.test.callback_lifetime",
            (),
        )
        owner.site = site
        register_fallback(site, owner)
        callback = runtime.get_global_func(site.fallback_name)
        self.assertFalse(callback())
        self.assertIsInstance(owner._pending_fallback_error, KeyboardInterrupt)
        self.assertIsNone(owner._pending_dispatch_update)
        self.assertEqual(site.fallback_call_count, 1)
        owner_ref = weakref.ref(owner)
        del owner
        gc.collect()
        self.assertIsNone(owner_ref())
        self.assertIsNone(
            runtime.get_global_func(site.fallback_name, allow_missing=True)
        )

    def test_capture_restores_pruning_and_maps_wrappers(self):
        from unittest.mock import patch
        from torch._dynamo.variables.functions import DynamoTritonHOPifier
        import triton
        from triton.runtime import autotuner
        from test.e2e.test_multibranch_launch import copy_kernel

        original = copy_kernel.early_config_prune
        variable = SimpleNamespace(kernel=copy_kernel)
        before = torch._inductor.config.unsafe_ignore_unsupported_triton_autotune_args

        def tracing(hopifier, variable, *args, **kwargs):
            self.assertIsNone(variable.kernel.early_config_prune)
            wrapped = autotuner.autotune(configs=copy_kernel.configs, key=[])(
                copy_kernel.fn
            )
            self.assertIs(_SOURCE_TUNERS[wrapped], copy_kernel)
            raise RuntimeError("trace interrupted")

        with patch.object(DynamoTritonHOPifier, "call_triton_kernel", tracing):
            with self.assertRaisesRegex(RuntimeError, "trace interrupted"):
                with capture_triton_tuners():
                    self.assertTrue(
                        torch._inductor.config.unsafe_ignore_unsupported_triton_autotune_args
                    )
                    DynamoTritonHOPifier().call_triton_kernel(variable)
        self.assertIs(copy_kernel.early_config_prune, original)
        self.assertEqual(
            torch._inductor.config.unsafe_ignore_unsupported_triton_autotune_args,
            before,
        )
        self.assertIsInstance(copy_kernel, triton.runtime.autotuner.Autotuner)

    def test_policy_fingerprint(self):
        source = tuner(["N"], [align])
        before = policy_fingerprint(source)
        source.strategy = [exact]
        self.assertNotEqual(before, policy_fingerprint(source))
        source.fn = object()
        site = SimpleNamespace(
            source_tuner=source, fingerprint=policy_fingerprint(source)
        )
        source._run_mode = "train"
        self.assertFalse(eligible(site))


class RouteMapUnitTest(unittest.TestCase):
    @staticmethod
    def route(strategy="align32", jit_mode="align16", **kwargs):
        from trident.triton_dispatch import RouteMapSpec

        return RouteMapSpec(
            site="unit",
            operand_index=0,
            min_value=0 if strategy == "align32" else 1,
            max_value=(1 << 31) - 1,
            strategy=strategy,
            jit_mode=jit_mode,
            residual_key=kwargs.get("residual_key", ()),
            residual_guard_attrs=kwargs.get("residual_guard_attrs", ()),
        )

    @staticmethod
    def spec(**kwargs):
        from trident.triton_dispatch import PendingDispatchCase

        fields = dict(
            tuner_guard=(("int_range", 0, 33, 64),),
            specializations=(("variable", (("kind", "i32"),)),),
            cubin=b"unit-cubin",
            arch=80,
            kernel_name="unit_kernel",
            signature=((0, "i32"),),
            constexprs=(),
            grid=(("operand", 0), ("const", 1), ("const", 1)),
            block=(32, 1, 1),
            shared=0,
        )
        fields.update(kwargs)
        return PendingDispatchCase(**fields)

    def test_boundary_rows_and_alignment_classes(self):
        from trident.triton_dispatch import compute_route_key

        values = (0, 1, 2, 3, 4, 5, 8, 16, 17, 32, 33, 48, 64, 65)
        rows = (0, 1, 2, 3, 3, 4, 4, 5, 6, 6, 7, 7, 7, 8)
        route = self.route()
        for value, row in zip(values, rows, strict=True):
            with self.subTest(value=value):
                self.assertEqual(
                    compute_route_key(route, value),
                    2 * row + int(value % 16 == 0),
                )
        self.assertNotEqual(compute_route_key(route, 4), compute_route_key(route, 8))
        self.assertEqual(
            [compute_route_key(route, v) for v in (1266, 1248, 1264)], [90, 89, 91]
        )
        for strategy, bucket in (("align32", align), ("log", log)):
            route = self.route(strategy, "none")
            candidates = values if strategy == "align32" else values[1:]
            for a in candidates:
                for b in candidates:
                    self.assertEqual(
                        compute_route_key(route, a) == compute_route_key(route, b),
                        bucket(a) == bucket(b),
                    )

    def test_real_libtuner_strategies(self):
        import ast
        import math
        from pathlib import Path
        from typing import Union
        from trident.triton_dispatch import compute_route_key

        path = Path("/workspace/FlagGems/src/flag_gems/utils/libentry.py")
        if not path.exists():
            self.skipTest("FlagGems strategy source unavailable")
        # Read the actual functions without importing FlagGems' CUDA device probe.
        source = ast.parse(path.read_text())
        functions = [
            node
            for node in source.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"align32_strategy", "log2_strategy"}
        ]
        self.assertEqual(len(functions), 2)
        for node in functions:
            node.decorator_list = []
        namespace = {"math": math, "Union": Union}
        exec(
            compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        align32_strategy = namespace["align32_strategy"]
        log2_strategy = namespace["log2_strategy"]
        values = (0, 1, 2, 3, 4, 5, 8, 16, 17, 32, 33, 48, 64, 65)
        for strategy, bucket in (("align32", align32_strategy), ("log", log2_strategy)):
            route = self.route(strategy, "none")
            candidates = values if strategy == "align32" else values[1:]
            for a in candidates:
                for b in candidates:
                    self.assertEqual(
                        compute_route_key(route, a) == compute_route_key(route, b),
                        bucket(a) == bucket(b),
                    )

    def test_full_i32_domain_type_and_exact(self):
        from dataclasses import replace
        from trident.triton_dispatch import compute_route_key

        route = self.route()
        for value in (True, False, 1.0, "48", None, -1, 1 << 31, 1 << 80):
            self.assertIsNone(compute_route_key(route, value))
        self.assertEqual(compute_route_key(route, (1 << 31) - 1), 134217738)
        self.assertIsNone(compute_route_key(self.route("log"), 0))
        exact_route = replace(
            route,
            strategy="exact",
            min_value=10,
            max_value=15,
            jit_mode="none",
        )
        self.assertEqual(compute_route_key(exact_route, 10), 0)
        self.assertEqual(compute_route_key(exact_route, 15), 5)

    def test_jit_compatibility(self):
        from trident.triton_dispatch import _operand_jit_compatible

        for specialization, none, aligned in (
            (("variable", (("kind", "i32"),)), True, True),
            (("variable", (("kind", "i64"), ("exclude_one", True))), True, True),
            (("variable", (("kind", "i64"), ("exclude_i32", True))), False, False),
            (("variable", (("kind", "f32"),)), False, False),
            (("variable", (("kind", "i32"), ("divisibility", 16))), False, True),
            (("variable", (("kind", "i32"), ("not_divisible", 16))), False, True),
            (("variable", (("kind", "i32"), ("divisibility", 8))), False, False),
            (("variable", (("kind", "i32"), ("not_divisible", 8))), False, False),
            (("constant", 1), False, False),
            (("variable_const", (("kind", "i32"),), 1), False, False),
        ):
            spec = self.spec(specializations=(specialization,))
            self.assertEqual(_operand_jit_compatible(spec, 0, "none"), none)
            self.assertEqual(_operand_jit_compatible(spec, 0, "align16"), aligned)

    def test_residual_guards_and_capture(self):
        from dataclasses import replace
        from trident.triton_dispatch import (
            residual_key_and_attrs,
            route_key_for_capture,
            route_map_attr,
        )

        spec = self.spec(
            tuner_guard=(("int_range", 0, 33, 64), ("int_range", 1, 65, 96)),
            specializations=(
                ("variable", (("kind", "i32"), ("not_divisible", 16))),
                ("variable", (("kind", "i32"), ("not_divisible", 16))),
                ("constant", 16),
            ),
            config_indices=(2,),
        )
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            key, attrs = residual_key_and_attrs(spec, 0)
            self.assertTrue(attrs)
            self.assertNotIn("operand_index = 0", " ".join(attrs))
            self.assertNotIn("operand_index = 2", " ".join(attrs))
            route = self.route(residual_key=key, residual_guard_attrs=attrs)
            self.assertIn('site = "unit"', str(route_map_attr(route)))
            site = SimpleNamespace(route_spec=route)
            self.assertEqual(route_key_for_capture(site, spec, (49, 65, 16)), 14)
            changed = replace(
                spec, tuner_guard=(("int_range", 0, 33, 64), ("int_range", 1, 97, 128))
            )
            self.assertIsNone(route_key_for_capture(site, changed, (49, 97, 16)))
            aligned = replace(
                spec,
                specializations=(
                    spec.specializations[0],
                    ("variable", (("kind", "i32"), ("divisibility", 16))),
                    spec.specializations[2],
                ),
            )
            self.assertIsNone(route_key_for_capture(site, aligned, (49, 80, 16)))
            self.assertIsNone(route_key_for_capture(site, spec, (1 << 31, 65, 16)))
            self.assertIsNone(
                route_key_for_capture(
                    SimpleNamespace(route_spec=None), spec, (49, 65, 16)
                )
            )

    def test_build_route_eligibility_full_domain_and_constant_operands(self):
        from unittest.mock import patch
        from trident.triton_dispatch import build_route_map_spec

        param = SimpleNamespace(
            do_not_specialize=False, do_not_specialize_on_alignment=False
        )
        source = tuner(["N"], [align])
        site = SimpleNamespace(
            source_tuner=source, names=("N",), jit_fn=SimpleNamespace(params=[param])
        )
        dynamic = SimpleNamespace(owner=SimpleNamespace(name="test.dynamic"))
        spec = self.spec()
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            with patch("trident.triton_dispatch.eligible", return_value=True):
                for strategy in (align, log):
                    source.strategy = [strategy]
                    route, index = build_route_map_spec(
                        site, spec, [dynamic], [48], "__unit_route"
                    )
                    self.assertEqual(route.max_value, (1 << 31) - 1)
                    self.assertEqual(index, 15)
                    param.do_not_specialize_on_alignment = True
                    route, _ = build_route_map_spec(
                        site, spec, [dynamic], [48], "__unit_route"
                    )
                    self.assertEqual(route.max_value, (1 << 31) - 1)
                    self.assertEqual(route.jit_mode, "none")
                    param.do_not_specialize_on_alignment = False
                source.strategy = [align]
                for value in (True, 48.0, -1, 1 << 31):
                    self.assertIsNone(
                        build_route_map_spec(
                            site, spec, [dynamic], [value], "__unit_route"
                        )
                    )
                for name in ("arith.constant", "tvm_ffi_abi.constant.int"):
                    constant_value = SimpleNamespace(owner=SimpleNamespace(name=name))
                    self.assertIsNone(
                        build_route_map_spec(
                            site, spec, [constant_value], [48], "__unit_route"
                        )
                    )
                for hook in ("early_config_prune", "perf_model"):
                    setattr(source, hook, object())
                    self.assertIsNone(
                        build_route_map_spec(
                            site, spec, [dynamic], [48], "__unit_route"
                        )
                    )
                    setattr(source, hook, None)
                for strategy in (exact, lambda value: value // 100):
                    source.strategy = [strategy]
                    self.assertIsNone(
                        build_route_map_spec(
                            site, spec, [dynamic], [48], "__unit_route"
                        )
                    )
            source.strategy = [align]
            with patch("trident.triton_dispatch.eligible", return_value=False):
                self.assertIsNone(
                    build_route_map_spec(site, spec, [dynamic], [48], "__unit_route")
                )
            site.source_tuner = None
            self.assertIsNone(
                build_route_map_spec(site, spec, [dynamic], [48], "__unit_route")
            )

    def test_body_equivalence_keeps_grid_and_abi(self):
        from dataclasses import replace

        spec = self.spec()
        self.assertEqual(
            spec.equivalence_key,
            replace(spec, tuner_guard=(("int_range", 0, 65, 96),)).equivalence_key,
        )
        for changed in (
            replace(spec, grid=(("const", 1),) * 3),
            replace(spec, signature=((0, "i64"),)),
            replace(spec, specializations=(("variable", (("kind", "i64"),)),)),
            replace(spec, block=(64, 1, 1)),
            replace(spec, shared=128),
            replace(spec, cluster=(2, 1, 1)),
        ):
            self.assertEqual(spec.cubin, changed.cubin)
            self.assertNotEqual(spec.equivalence_key, changed.equivalence_key)


def compile_route_engine(site="unit", on_destroy=None):
    """Build a CPU module whose getter and JIT lookup borrow the same holder."""
    import ctypes
    from trident.core import passmanager, register_all_passes
    from trident.core.execution_engine import ExecutionEngine
    from trident.utils.runtime import find_runtime_libraries

    ctx = ir.Context()
    register_all_dialects(ctx)
    register_all_passes()
    with ctx:
        module = ir.Module.parse(f'''module {{
          func.func @lookup(%key: i64) -> i32 attributes {{llvm.emit_c_interface}} {{
            %map = tvm_ffi_abi.route_map.get "{site}" : !tvm_ffi_abi.route_map_ref
            %id = tvm_ffi_abi.route_map.lookup %map, %key : !tvm_ffi_abi.route_map_ref, i64 -> i32
            return %id : i32
          }}
        }}''')
        passmanager.PassManager.parse("builtin.module(trident-lowering-pipeline)").run(
            module.operation
        )
        if on_destroy is not None:
            text = (
                str(module)
                .replace("module {", "module {\n  llvm.func @test_route_destroyed()", 1)
                .replace(
                    "llvm.call @trident_route_map_destroy(%2) : (!llvm.ptr) -> ()",
                    "llvm.call @trident_route_map_destroy(%2) : (!llvm.ptr) -> ()\n    llvm.call @test_route_destroyed() : () -> ()",
                )
            )
            module = ir.Module.parse(text)
        engine = ExecutionEngine(
            module, opt_level=3, shared_libs=find_runtime_libraries()
        )
        if on_destroy is not None:
            engine.raw_register_runtime(
                "test_route_destroyed", ctypes.cast(on_destroy, ctypes.c_void_p)
            )
        engine.initialize()
    out = ctypes.c_void_p()
    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(out))
    getter = engine.raw_lookup(f"__trident_get_routes_{site}")
    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(getter)(ptrs)
    assert out.value
    return ctx, module, engine, int(out.value)


def compiled_route_lookup(engine, key):
    import ctypes

    argument, output = ctypes.c_int64(key), ctypes.c_int32()
    engine.invoke("lookup", ctypes.pointer(argument), ctypes.pointer(output))
    return output.value


class RouteMapLifecycleUnitTest(unittest.TestCase):
    def test_module_isolation_growth_and_cow_migration(self):
        from trident.triton_dispatch import (
            route_map_copy,
            route_map_insert,
            route_map_lookup,
            route_map_size,
        )

        first = compile_route_engine("same_site")
        second = compile_route_engine("same_site")
        self.assertNotEqual(first[3], second[3])
        for key in range(192):
            self.assertEqual(route_map_insert(first[3], key, key + 1), 0)
        self.assertEqual(route_map_size(first[3]), 192)
        self.assertEqual(route_map_size(second[3]), 0)
        self.assertEqual(route_map_copy(second[3], first[3]), 0)
        # Grow both copies independently after Map's COW snapshot.
        self.assertEqual(route_map_insert(first[3], 300, 7), 0)
        self.assertEqual(route_map_insert(second[3], 301, 8), 0)
        for key in range(192):
            for entry in (first, second):
                self.assertEqual(route_map_lookup(entry[3], key), key + 1)
                self.assertEqual(compiled_route_lookup(entry[2], key), key + 1)
        self.assertEqual(compiled_route_lookup(first[2], 301), 0)
        self.assertEqual(compiled_route_lookup(second[2], 300), 0)
        self.assertEqual(route_map_insert(first[3], 0, 1), 0)
        self.assertEqual(route_map_insert(first[3], 0, 2), 1)
        self.assertEqual(compiled_route_lookup(first[2], 0), 1)

    def test_engine_retirement_runs_module_dtor_once(self):
        import ctypes
        from trident.triton_dispatch import route_map_insert

        events = []
        callback = ctypes.CFUNCTYPE(None)(lambda: events.append("destroy"))
        entry = compile_route_engine("retired", callback)
        self.assertEqual(route_map_insert(entry[3], 91, 2), 0)
        self.assertEqual(events, [])
        del entry
        gc.collect()
        self.assertEqual(events, ["destroy"])
        gc.collect()
        self.assertEqual(events, ["destroy"])


class RouteCommitUnitTest(unittest.TestCase):
    def setUp(self):
        import threading
        from trident.backend import TridentGraphModule

        self.gm = TridentGraphModule(lambda x: x)
        self.spec = RouteMapUnitTest.spec()
        from trident.triton_dispatch import route_map_insert, route_map_lookup

        self.route_engine = compile_route_engine()
        self.buf = self.route_engine[3]
        self.lookup = lambda key: route_map_lookup(self.buf, key)
        self.insert = lambda key, cid: route_map_insert(self.buf, key, cid)
        self.insert(90, 1)
        self.site = SimpleNamespace(
            host_id=0,
            lock=threading.Lock(),
            route_spec=RouteMapUnitTest.route(),
            same_semantic_epoch=lambda: True,
            active_route_ptr=self.buf,
            equivalence_to_case_id={self.spec.equivalence_key: 1},
            route_map={90: 1},
            route_clauses={90: (self.spec.tuner_guard, self.spec.specializations)},
            route_update_count=0,
            cases=[self.spec],
            case_ids=[1],
        )
        self.gm._dispatch_sites = [self.site]

    def test_data_only_zero_clone_or_compile_and_idempotency(self):
        from unittest.mock import Mock, patch

        module = Mock()
        self.gm._sub_modules = [module]
        value = torch.zeros(1)

        def execute():
            value.add_(1)
            self.gm._pending_dispatch_update = (self.site, self.spec, 91)
            return value

        self.gm.executor = execute
        with (
            patch.object(self.site, "same_semantic_epoch", return_value=True),
            patch("trident.backend.apply_dispatch_update_to_trial") as apply,
            patch("trident.backend.ExecutionEngine") as engine,
            patch.object(self.gm, "stub_compile_with_replacement") as compile_trial,
            patch.object(self.gm, "_compile_sub_module") as compile_submodule,
        ):
            self.assertIs(self.gm(), value)
            self.assertEqual(value.item(), 1)
            self.assertEqual(self.lookup(91), 1)
            self.assertEqual(self.site.route_map, {90: 1, 91: 1})
            self.assertEqual(self.site.route_update_count, 1)
            self.assertIs(self.gm(), value)
            self.assertEqual(value.item(), 2)
            self.assertEqual(self.site.route_update_count, 1)
            module.operation.clone.assert_not_called()
            apply.assert_not_called()
            engine.assert_not_called()
            compile_trial.assert_not_called()
            compile_submodule.assert_not_called()
        self.assertEqual(self.gm._host_jit_count, 0)
        self.assertEqual(self.gm._sub_module_compile_count, 0)
        self.assertEqual(self.gm._dispatcher_compile_count, 0)
        self.assertEqual(self.site.cases, [self.spec])
        self.assertIsNone(self.gm._pending_dispatch_update)

    def test_same_key_conflict_invalidates_only_conflicting_slot(self):
        from dataclasses import replace
        from unittest.mock import patch

        conflicting = replace(self.spec, cubin=b"different-body")
        self.insert(89, 1)
        self.site.route_map[89] = 1
        with patch.object(self.site, "same_semantic_epoch", return_value=True):
            with self.assertWarnsRegex(RuntimeWarning, "conflict"):
                self.gm._commit_dispatch_update(self.site, conflicting, 90)
        self.assertEqual(self.lookup(90), 0)
        self.assertEqual(self.lookup(89), 1)
        self.assertEqual(self.site.route_map, {89: 1})
        self.assertNotIn(90, self.site.route_clauses)
        self.assertEqual(self.site.route_update_count, 0)

    def test_semantic_epoch_invalidates_all_routes(self):
        from unittest.mock import patch

        self.insert(89, 1)
        self.site.route_map[89] = 1
        with patch.object(self.site, "same_semantic_epoch", return_value=False):
            with self.assertWarnsRegex(RuntimeWarning, "semantic epoch"):
                self.gm._commit_dispatch_update(self.site, self.spec, 91)
        self.assertEqual((self.lookup(89), self.lookup(90), self.lookup(91)), (0, 0, 0))
        self.assertEqual(self.site.route_map, {})
        self.assertEqual(self.site.route_clauses, {})

    def test_trial_failure_keeps_old_map_module_and_slots(self):
        import ctypes
        from dataclasses import replace
        from unittest.mock import patch

        with self.gm.ctx, ir.Location.unknown():
            module = ir.Module.create()
        self.gm._sub_modules = [module]
        entry = SimpleNamespace(
            engine=object(), route_ptrs={self.site.route_spec.site: self.buf}
        )
        self.gm._compiled_sub_modules = [entry]
        slot = ctypes.c_void_p(12345)
        self.gm._dispatcher_state = SimpleNamespace(
            slot_cells={"main_0": slot},
            active_engines=[entry.engine],
            retired_resources=[],
            readers_lock=threading.Lock(),
            active_readers=[0],
        )
        new_spec = replace(self.spec, cubin=b"new-body")
        result = torch.zeros(1)

        def execute():
            result.add_(1)
            self.gm._pending_dispatch_update = (self.site, new_spec, 91)
            return result

        self.gm.executor = execute
        with (
            patch.object(self.site, "same_semantic_epoch", return_value=True),
            patch(
                "trident.backend.apply_dispatch_update_to_trial",
                return_value=([self.spec, new_spec], [1, 2], 2),
            ),
            patch.object(
                self.gm,
                "stub_compile_with_replacement",
                side_effect=RuntimeError("route trial failure"),
            ) as compile_trial,
        ):
            with self.assertWarnsRegex(RuntimeWarning, "route trial failure"):
                self.assertIs(self.gm(), result)
        self.assertEqual(result.item(), 1)
        compile_trial.assert_called_once()
        self.assertEqual(
            compile_trial.call_args.kwargs["route_initial_data"],
            {self.site.route_spec.site: {91: 2}},
        )
        self.assertIs(self.gm._sub_modules[0], module)
        self.assertIs(self.gm._compiled_sub_modules[0], entry)
        self.assertIs(self.site.active_route_ptr, self.buf)
        self.assertEqual(slot.value, 12345)
        self.assertEqual(self.site.route_map, {90: 1})
        self.assertEqual((self.lookup(90), self.lookup(91)), (1, 0))
        self.assertEqual(self.site.cases, [self.spec])
        self.assertIs(self.gm.executor, execute)
        self.assertIsNone(self.gm._pending_dispatch_update)

    def test_stale_pending_uses_current_holder_and_keeps_newer_routes(self):
        from unittest.mock import patch
        from trident.triton_dispatch import (
            route_map_copy,
            route_map_insert,
            route_map_lookup,
        )

        current = compile_route_engine("current")
        self.assertEqual(route_map_copy(current[3], self.buf), 0)
        self.assertEqual(route_map_insert(current[3], 89, 1), 0)
        self.site.active_route_ptr = current[3]
        self.site.route_map[89] = 1
        with patch.object(self.site, "same_semantic_epoch", return_value=True):
            self.gm._commit_dispatch_update(self.site, self.spec, 91)
        self.assertEqual(route_map_lookup(current[3], 91), 1)
        self.assertEqual(route_map_lookup(current[3], 89), 1)
        self.assertEqual(self.lookup(91), 0)
        self.assertEqual(self.site.route_map, {89: 1, 90: 1, 91: 1})

    def test_concurrent_calls_keep_pending_isolated_and_insert_idempotently(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        barrier = threading.Barrier(4)
        executions = []

        def execute(key):
            executions.append(key)
            self.gm._pending_dispatch_update = (self.site, self.spec, key)
            barrier.wait(timeout=10)
            return key

        self.gm.executor = execute
        with patch.object(self.site, "same_semantic_epoch", return_value=True):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(self.gm, (89, 91, 91, 92)))
        self.assertEqual(results, [89, 91, 91, 92])
        self.assertEqual(len(executions), 4)
        self.assertEqual(self.site.route_update_count, 3)
        self.assertEqual(self.site.route_map, {89: 1, 90: 1, 91: 1, 92: 1})
        for key in (89, 90, 91, 92):
            self.assertEqual(self.lookup(key), 1)

    def test_runtime_lookup_and_insert_errors_do_not_edit_routes(self):
        from unittest.mock import patch

        for helper in ("route_map_lookup", "route_map_insert"):
            with self.subTest(helper=helper):
                with (
                    patch.object(self.site, "same_semantic_epoch", return_value=True),
                    patch(f"trident.backend.{helper}", return_value=-2),
                ):
                    with self.assertWarnsRegex(RuntimeWarning, helper):
                        self.gm._commit_dispatch_update(self.site, self.spec, 91)
                self.assertEqual(self.lookup(90), 1)
                self.assertEqual(self.lookup(91), 0)
                self.assertEqual(self.site.route_map, {90: 1})

    def test_post_bind_failure_restores_published_metadata_slots_and_holder(self):
        import ctypes
        from dataclasses import replace
        from unittest.mock import patch
        from trident.backend import _CompiledSubModule, _DispatcherState

        with self.gm.ctx, ir.Location.unknown():
            module = ir.Module.create()
        current = compile_route_engine("replacement")
        old = _CompiledSubModule(
            module, self.route_engine[2], {"main_0": 11}, {"unit": self.buf}
        )
        new = _CompiledSubModule(None, current[2], {"main_0": 22}, {"unit": current[3]})
        old_entries = [old]
        self.gm._sub_modules = [module]
        self.gm._compiled_sub_modules = old_entries
        slot = ctypes.c_void_p(11)
        state = _DispatcherState(
            object(), ("main_0",), {"main_0": slot}, [old.engine], lambda: None
        )
        self.gm._dispatcher_state = state

        def executor():
            return None

        self.gm.executor = executor
        changed = replace(self.spec, cubin=b"new-body")

        def publish(*args, **kwargs):
            self.gm._compiled_sub_modules = [new]
            state.active_engines[0] = new.engine
            slot.value = 22
            self.gm._host_jit_count += 1
            return lambda: "new"

        def fail_binding(*args):
            self.site.active_route_ptr = current[3]
            raise RuntimeError("post-bind failure")

        with (
            patch.object(self.site, "same_semantic_epoch", return_value=True),
            patch(
                "trident.backend.apply_dispatch_update_to_trial",
                return_value=([self.spec, changed], [1, 2], 2),
            ),
            patch.object(self.gm, "stub_compile_with_replacement", side_effect=publish),
            patch.object(self.gm, "_bind_active_route_ptrs", side_effect=fail_binding),
        ):
            with self.assertWarnsRegex(RuntimeWarning, "post-bind failure"):
                self.gm._commit_dispatch_update(self.site, changed, 91)
        self.assertIs(self.gm._compiled_sub_modules, old_entries)
        self.assertIs(self.gm._sub_modules[0], module)
        self.assertIs(state.active_engines[0], old.engine)
        self.assertEqual(slot.value, 11)
        self.assertEqual(self.site.active_route_ptr, self.buf)
        self.assertEqual(self.site.route_map, {90: 1})
        self.assertEqual(self.site.cases, [self.spec])
        self.assertIs(self.gm.executor, executor)
        self.assertEqual(self.gm._host_jit_count, 0)

    def test_initial_seed_and_full_rebuild_copy_live_data_only_routes(self):
        from unittest.mock import patch
        from trident.backend import _CompiledSubModule
        from trident.triton_dispatch import route_map_copy, route_map_lookup

        self.site.active_route_ptr = None
        self.assertEqual(
            self.gm._collect_route_seed_for_host(0), ({}, {"unit": {90: 1}})
        )
        self.site.active_route_ptr = self.buf
        # Deliberately do not mirror this entry: rebuilding must trust C++ Map.
        self.insert(91, 1)
        self.assertEqual(
            self.gm._collect_route_seed_for_host(0), ({"unit": self.buf}, {})
        )
        with self.gm.ctx, ir.Location.unknown():
            module = ir.Module.create()
        old = _CompiledSubModule(module, self.route_engine[2], {}, {"unit": self.buf})
        old_entries = [old]
        self.gm._sub_modules = [module]
        self.gm._compiled_sub_modules = old_entries
        self.gm._dispatcher = SimpleNamespace(symbols=lambda: ())
        fresh = compile_route_engine("fresh")
        new = _CompiledSubModule(module, fresh[2], {}, {"unit": fresh[3]})

        def compile_module(source, symbols, seeds, copy_from):
            self.assertIs(self.gm._compiled_sub_modules, old_entries)
            self.assertEqual(seeds, {})
            self.assertEqual(copy_from, {"unit": self.buf})
            self.assertEqual(route_map_copy(fresh[3], copy_from["unit"]), 0)
            return new

        state = SimpleNamespace(executor=lambda: None)
        with (
            patch.object(self.gm, "_compile_sub_module", side_effect=compile_module),
            patch.object(self.gm, "_compile_dispatcher", return_value=state),
        ):
            executor = self.gm.stub_compile()
        self.assertIs(executor, state.executor)
        self.assertIs(self.gm.executor, state.executor)
        self.assertIs(self.gm._compiled_sub_modules[0], new)
        self.assertEqual(self.site.active_route_ptr, fresh[3])
        self.assertEqual(route_map_lookup(fresh[3], 91), 1)
        self.assertEqual(compiled_route_lookup(fresh[2], 91), 1)
        self.assertEqual(self.lookup(91), 1)
        published_entries = self.gm._compiled_sub_modules
        with patch.object(
            self.gm,
            "_compile_sub_module",
            side_effect=RuntimeError("route_map_copy failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "route_map_copy failed"):
                self.gm.stub_compile()
        self.assertIs(self.gm._compiled_sub_modules, published_entries)
        self.assertIs(self.gm.executor, state.executor)
        self.assertEqual(self.site.active_route_ptr, fresh[3])
        self.assertEqual(compiled_route_lookup(fresh[2], 91), 1)

    def test_callback_exception_never_retries_or_commits(self):
        from unittest.mock import patch

        calls = []

        def execute():
            calls.append(1)
            self.gm._pending_dispatch_update = (self.site, self.spec, 91)
            self.gm._pending_fallback_error = RuntimeError("callback failure")
            return None

        self.gm.executor = execute
        with patch.object(self.gm, "_commit_dispatch_update") as commit:
            with self.assertRaisesRegex(RuntimeError, "callback failure"):
                self.gm()
            commit.assert_not_called()
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.lookup(91), 0)
        self.assertIsNone(self.gm._pending_dispatch_update)
        self.assertIsNone(self.gm._pending_fallback_error)

    def test_no_pending_has_zero_route_work(self):
        from unittest.mock import patch

        result = object()
        self.gm.executor = lambda: result
        with patch.object(self.gm, "_commit_dispatch_update") as commit:
            self.assertIs(self.gm(), result)
            commit.assert_not_called()


class RouteMapBindingUnitTest(unittest.TestCase):
    @staticmethod
    def source(gm):
        with gm.ctx:
            return ir.Module.parse("""module {
              func.func @route_only(%m: i64, %value: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> {
                %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[]] case_ids = [1] route_map = #tvm_ffi_api.route_map<site = "test_routes", operand_index = 0, min_value = 0, max_value = 2147483647, strategy = "align32", jit_mode = "align16", residual_guards = []> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
                  tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
                }, {
                  tvm_ffi_api.dispatch_yield %value : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
                }
                return %r : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
              }
            }""")

    def test_trial_selects_matching_route_site_and_nonroute_fallback(self):
        from dataclasses import replace
        from trident.backend import TridentGraphModule
        from trident.triton_dispatch import apply_dispatch_update_to_trial

        for routed in (True, False):
            with self.subTest(routed=routed):
                gm = TridentGraphModule(lambda x: x)
                trial = self.source(gm)
                with gm.ctx, ir.Location.unknown():
                    original = list(trial.body.operations)[0]
                    other = original.operation.clone()
                    other.attributes["sym_name"] = ir.StringAttr.get("other")
                    trial.body.append(other)
                    dispatches = []

                    def collect(op):
                        if op.name == "tvm_ffi_api.triton_dispatch":
                            dispatches.append(op.opview)
                        return ir.WalkResult.ADVANCE

                    trial.operation.walk(collect)
                    spec = RouteMapUnitTest.spec()
                    clause = clause_attr(spec)
                    for index, dispatch in enumerate(dispatches):
                        dispatch.operation.attributes["cases"] = ir.ArrayAttr.get(
                            [ir.ArrayAttr.get([clause])]
                        )
                        if routed:
                            dispatch.operation.attributes["routeMap"] = (
                                ir.Attribute.parse(
                                    str(dispatch.routeMap).replace(
                                        '"test_routes"', f'"site_{index}"'
                                    )
                                )
                            )
                        else:
                            del dispatch.operation.attributes["routeMap"]
                            block = dispatch.regions[-1].blocks[0]
                            with ir.InsertionPoint(block.operations[0]):
                                ir.Operation.create(
                                    "tvm_ffi_api.global.call",
                                    results=[ir.Type.parse("!tvm_ffi_abi.none")],
                                    attributes={
                                        "name": ir.StringAttr.get(f"fallback_{index}")
                                    },
                                )
                    site = SimpleNamespace(
                        route_spec=replace(RouteMapUnitTest.route(), site="site_1")
                        if routed
                        else None,
                        fallback_name="fallback_1",
                        cases=[spec],
                    )
                    before = str(trial)
                    self.assertIsNone(apply_dispatch_update_to_trial(trial, site, spec))
                    self.assertEqual(str(trial), before)
                    trial.operation.verify()
                    site.route_spec = (
                        replace(site.route_spec, site="missing") if routed else None
                    )
                    site.fallback_name = "missing"
                    with self.assertRaisesRegex(RuntimeError, "uniquely identify"):
                        apply_dispatch_update_to_trial(trial, site, spec)

    def test_getter_after_ctor_then_copy_and_seed(self):
        import ctypes
        from unittest.mock import Mock, patch
        from trident.backend import TridentGraphModule

        gm = TridentGraphModule(lambda x: x)
        module = self.source(gm)
        before = str(module)
        engine = Mock()
        events = []
        engine.initialize.side_effect = lambda: events.append("ctor")

        def get(pointer):
            self.assertEqual(events, ["ctor"])
            slots = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))
            ctypes.cast(slots[0], ctypes.POINTER(ctypes.c_void_p))[0] = 123
            events.append("getter")

        getter = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(get)
        engine.raw_lookup.return_value = ctypes.cast(getter, ctypes.c_void_p).value
        with (
            patch("trident.backend.passmanager.PassManager") as passes,
            patch("trident.backend.ExecutionEngine", return_value=engine),
            patch(
                "trident.backend.route_map_copy",
                side_effect=lambda *args: events.append("copy") or 0,
            ) as copy,
            patch(
                "trident.backend.route_map_insert",
                side_effect=lambda *args: events.append("insert") or 0,
            ) as insert,
        ):
            entry = gm._compile_sub_module(
                module, (), {"test_routes": {90: 1}}, {"test_routes": 456}
            )
        self.assertEqual(events, ["ctor", "getter", "copy", "insert"])
        engine.raw_register_runtime.assert_not_called()
        engine.raw_lookup.assert_called_once_with("__trident_get_routes_test_routes")
        copy.assert_called_once_with(123, 456)
        insert.assert_called_once_with(123, 90, 1)
        self.assertEqual(entry.route_ptrs, {"test_routes": 123})
        self.assertEqual(str(module), before)
        passes.parse.return_value.run.assert_called_once()

    def test_getter_ctor_copy_and_seed_failure_refuse_publication(self):
        import ctypes
        from unittest.mock import Mock, patch
        from trident.backend import TridentGraphModule

        for failure in ("getter", "ctor", "copy", "insert", "case_id"):
            with self.subTest(failure=failure):
                gm = TridentGraphModule(lambda x: x)
                module = self.source(gm)
                old_entries = [object()]
                gm._compiled_sub_modules = old_entries
                engine = Mock()

                def get(pointer):
                    slots = ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))
                    ctypes.cast(slots[0], ctypes.POINTER(ctypes.c_void_p))[0] = (
                        0 if failure == "ctor" else 123
                    )

                getter = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(get)
                engine.raw_lookup.return_value = (
                    0
                    if failure == "getter"
                    else ctypes.cast(getter, ctypes.c_void_p).value
                )
                with (
                    patch("trident.backend.passmanager.PassManager"),
                    patch("trident.backend.ExecutionEngine", return_value=engine),
                    patch(
                        "trident.backend.route_map_copy",
                        return_value=-1 if failure == "copy" else 0,
                    ),
                    patch(
                        "trident.backend.route_map_insert",
                        return_value=-1 if failure == "insert" else 0,
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, failure):
                        gm._compile_sub_module(
                            module,
                            (),
                            {"test_routes": {90: 2 if failure == "case_id" else 1}},
                            {"test_routes": 456},
                        )
                self.assertIs(gm._compiled_sub_modules, old_entries)
                self.assertEqual(gm._sub_module_compile_count, 0)

    def test_failed_slot_publication_restores_old_version(self):
        import ctypes
        from unittest.mock import patch

        from trident.backend import (
            TridentGraphModule,
            _CompiledSubModule,
            _DispatcherState,
        )

        gm = TridentGraphModule(lambda x: x)
        original, trial = object(), object()
        old = _CompiledSubModule(original, object(), {"main_0": 11, "aux": 12}, {})
        new = _CompiledSubModule(
            trial, object(), {"main_0": 21, "aux": 22}, {"routes": object()}
        )
        gm._sub_modules = [original]
        gm._compiled_sub_modules = [old]
        gm._dispatcher = SimpleNamespace(symbols=lambda: ("main_0", "aux"))
        first = ctypes.c_void_p(11)
        test = self

        class FailingCell:
            value_before = 12
            failed = False

            @property
            def value(self):
                return self.value_before

            @value.setter
            def value(self, pointer):
                if not self.failed:
                    test.assertIs(state.active_engines[0], new.engine)
                    test.assertEqual(first.value, 21)
                    self.failed = True
                    raise RuntimeError("publication failure")
                self.value_before = pointer

        second = FailingCell()
        state = _DispatcherState(
            object(),
            ("main_0", "aux"),
            {"main_0": first, "aux": second},
            [old.engine],
            lambda: None,
        )
        gm._dispatcher_state = state
        with patch.object(gm, "_compile_sub_module", return_value=new):
            with self.assertRaisesRegex(RuntimeError, "publication failure"):
                gm.stub_compile_with_replacement(0, trial)
        self.assertEqual((first.value, second.value), (11, 12))
        self.assertIs(state.active_engines[0], old.engine)
        self.assertIs(gm._compiled_sub_modules[0], old)
        self.assertIs(gm._sub_modules[0], original)
        self.assertEqual(gm._host_jit_count, 0)

    def test_hot_swap_reclaims_engines_after_readers_finish(self):
        from unittest.mock import patch

        from trident.backend import TridentGraphModule, _CompiledSubModule

        class Engine:
            pass

        for in_flight in (False, True):
            with self.subTest(in_flight=in_flight):
                entered, release = threading.Event(), threading.Event()
                block = [False]
                errors = []

                def native(value):
                    if block[0]:
                        entered.set()
                        if not release.wait(10):
                            raise RuntimeError("reader timed out")
                    return value

                gm = TridentGraphModule(lambda x: x)
                fake_runtime = SimpleNamespace(**vars(runtime))
                fake_runtime.Function = SimpleNamespace(
                    __from_mlir_packed_safe_call__=lambda *args, **kwargs: native
                )
                with patch("trident.backend.runtime", fake_runtime):
                    gm.compile(torch.ones(2))
                state = gm._dispatcher_state
                old_engine = Engine()
                old_ref = weakref.ref(old_engine)
                old_entry = gm._compiled_sub_modules[0]
                gm._compiled_sub_modules[0] = _CompiledSubModule(
                    old_entry.module, old_engine, old_entry.symbols
                )
                state.active_engines[0] = old_engine
                del old_entry, old_engine
                stale = Engine()
                stale_ref = weakref.ref(stale)
                state.retired_resources.append(stale)
                del stale

                def read():
                    try:
                        state.executor(torch.ones(2))
                    except BaseException as exc:
                        errors.append(exc)

                reader = None
                if in_flight:
                    block[0] = True
                    reader = threading.Thread(target=read)
                    reader.start()
                    self.assertTrue(entered.wait(10))
                    self.assertEqual(state.active_readers[0], 1)
                try:
                    trial = object()
                    new_entry = _CompiledSubModule(
                        trial, Engine(), dict(gm._compiled_sub_modules[0].symbols)
                    )
                    with patch.object(
                        gm, "_compile_sub_module", return_value=new_entry
                    ):
                        gm.stub_compile_with_replacement(0, trial)
                    gc.collect()
                    if in_flight:
                        self.assertIsNotNone(old_ref())
                        self.assertIn(old_ref(), state.retired_resources)
                    else:
                        self.assertEqual(state.retired_resources, [])
                        self.assertIsNone(old_ref())
                        self.assertIsNone(stale_ref())
                finally:
                    release.set()
                    if reader is not None:
                        reader.join(10)
                        self.assertFalse(reader.is_alive())
                self.assertEqual(errors, [])
                self.assertEqual(state.active_readers[0], 0)
                self.assertEqual(state.retired_resources, [])
                gc.collect()
                self.assertIsNone(old_ref())
                self.assertIsNone(stale_ref())


class FunctionMapUnitTest(unittest.TestCase):
    def test_one_specialization_and_body_identity(self):
        from dataclasses import replace

        from trident.triton_dispatch import (
            ArgSchema,
            PendingDispatchCase,
            _operand_jit_compatible,
            canonical_body_key,
        )

        spec = PendingDispatchCase(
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
        self.assertTrue(_operand_jit_compatible(spec, 0, "align16", 1))
        self.assertFalse(_operand_jit_compatible(spec, 0, "align16", 2))
        site = SimpleNamespace(
            device=0, arg_schema=ArgSchema((0,), ("m",), ("!tvm_ffi_abi.int",), ())
        )
        key = canonical_body_key(site, spec)
        self.assertNotEqual(
            key, canonical_body_key(site, replace(spec, grid=(("const", 2),) * 3))
        )
        self.assertNotEqual(
            key, canonical_body_key(site, replace(spec, cubin=b"other"))
        )

    def test_function_route_attribute_and_site_names(self):
        from trident.triton_dispatch import (
            FunctionRouteSpec,
            RouteFieldSpec,
            function_route_attr,
        )

        ctx = ir.Context()
        register_all_dialects(ctx)
        with ctx, ir.Location.unknown(ctx):
            route = FunctionRouteSpec(
                "site-name",
                (RouteFieldSpec(0, 0, 1024, "align32", "align16", 0, 28),),
                (),
                (),
                (0,),
            )
            self.assertEqual(route.sanitized_site, "encoded.736974652d6e616d65")
            self.assertIn("schema_indices = [0]", str(function_route_attr(route)))
