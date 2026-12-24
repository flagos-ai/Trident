# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Pure guard recipes, symbolic grids, and controlled callback lifetimes."""

import gc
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
    build_jit_guard,
    capture_triton_tuners,
    _SOURCE_TUNERS,
    eligible,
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
                (1, 1, None),
                (7, 7, None),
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
                    if isinstance(descriptor, int):
                        self.assertEqual(specs[0][0], "variable_const")
                        self.assertEqual(specs[0][2], descriptor)
                        self.assertNotIn("exclude_one", attr)
                        self.assertNotIn("not_divisible", attr)
                    else:
                        self.assertIn(required, attr)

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
            arg_names = ()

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
            self.assertIs(variable.kernel.early_config_prune, original)
            wrapped = autotuner.autotune(configs=copy_kernel.configs[:1], key=[])(
                copy_kernel.fn
            )
            self.assertIs(_SOURCE_TUNERS[wrapped], copy_kernel)
            self.assertIsNone(wrapped.early_config_prune)
            self.assertEqual(wrapped.keys, ["N"])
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

    def test_non_normal_tuner_mode_is_ineligible(self):
        source = tuner(["N"], [align])
        source.fn = annotated_int_kernel
        site = SimpleNamespace(source_tuner=source)
        self.assertTrue(eligible(site))
        source._run_mode = "train"
        self.assertFalse(eligible(site))
