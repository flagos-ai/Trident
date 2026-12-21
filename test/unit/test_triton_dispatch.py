# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Pure guard recipes, symbolic grids, and controlled callback lifetimes."""

import gc
import operator
import unittest
import weakref
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
import tvm_ffi as runtime
from trident.core import ir, register_all_dialects
from trident.core.dialects import tvm_ffi
from trident.triton_dispatch import (
    DispatchSite,
    PendingDispatchCase,
    build_grid_expr,
    build_jit_guard,
    build_tuner_guard,
    capture_triton_tuners,
    clause_attr,
    _SOURCE_TUNERS,
    eligible,
    emit_case,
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

    def test_case_grid_scales_only_clustered_axes(self):
        with ir.Context() as ctx:
            register_all_dialects(ctx)
            with ir.Location.unknown(), ir.InsertionPoint(ir.Module.create().body):
                for cluster, ctas, scaled in [
                    ((1, 1, 1), 1, (False, False, False)),
                    ((1, 1, 1), 2, (True, False, False)),
                    ((1, 2, 3), 6, (False, True, True)),
                ]:
                    spec = PendingDispatchCase(
                        (),
                        (),
                        b"",
                        90,
                        "kernel",
                        (),
                        (),
                        (("const", 7),) * 3,
                        (32, 1, 1),
                        0,
                        cluster,
                        num_ctas=ctas,
                    )
                    dispatch = tvm_ffi.api.TritonDispatchOp(
                        tvm_ffi.monad.ResultType.get(tvm_ffi.abi.NoneType.get()),
                        [],
                        ir.ArrayAttr.get([]),
                        1,
                    )
                    emit_case(dispatch, 0, [], spec)
                    launch = list(dispatch.regions[0].blocks[0].operations)[-2]
                    grid = (launch.gridSizeX, launch.gridSizeY, launch.gridSizeZ)
                    self.assertEqual(
                        tuple(v.owner.name == "arith.muli" for v in grid), scaled
                    )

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


class DispatchPublicationTest(unittest.TestCase):
    def test_trial_merges_only_at_matching_fallback(self):
        from dataclasses import replace
        from trident.triton_dispatch import (
            apply_dispatch_update_to_trial,
            clause_attr,
        )

        spec = PendingDispatchCase(
            (("int_range", 0, 33, 64),),
            (("variable", (("kind", "i32"),)),),
            b"unit",
            80,
            "kernel",
            (),
            (),
            (("const", 1),) * 3,
            (32, 1, 1),
            0,
        )
        site = SimpleNamespace(fallback_name="second", cases=[spec])
        with ir.Context() as ctx, ir.Location.unknown():
            register_all_dialects(ctx)
            source = """
              func.func @NAME(%m: i64, %v: !tvm_ffi_monad.result<!tvm_ffi_abi.none>) {
                %r = tvm_ffi_api.triton_dispatch (%m) : (i64) cases = [[CLAUSE]] -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
                  tvm_ffi_api.dispatch_yield %v : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
                }, {
                  %u = tvm_ffi_api.global.call "NAME"() : () -> !tvm_ffi_abi.none
                  tvm_ffi_api.dispatch_yield %v : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
                }
                return
              }
            """.replace("CLAUSE", str(clause_attr(spec)))
            trial = ir.Module.parse(
                source.replace("NAME", "first") + source.replace("NAME", "second")
            )
            other = replace(spec, tuner_guard=(("int_range", 0, 65, 96),))
            self.assertEqual(apply_dispatch_update_to_trial(trial, site, other), [spec])
            self.assertEqual(
                [
                    len(fn.body.blocks[0].operations[0].cases[0])
                    for fn in trial.body.operations
                ],
                [1, 2],
            )
            before = str(trial)
            self.assertIsNone(apply_dispatch_update_to_trial(trial, site, other))
            self.assertEqual(str(trial), before)
            site.fallback_name = "missing"
            with self.assertRaisesRegex(RuntimeError, "uniquely identify"):
                apply_dispatch_update_to_trial(trial, site, spec)
