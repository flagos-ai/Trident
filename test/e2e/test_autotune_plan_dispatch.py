# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Runtime kernel plans reuse one graph across tuning and specializations."""

import unittest
from unittest.mock import patch

import torch
import trident
import triton
import triton.language as tl

from trident.kernel_plan import KernelPlanResolver, resolve_source_tuner

from test.support.cuda import assert_no_cuda_leak


def prune_by_size(configs, named_args, **kwargs):
    n = {**named_args, **kwargs}["N"]
    return [c for c in configs if c.kwargs["BLOCK"] == (16 if n <= 32 else 128)]


@triton.autotune(
    configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 128})],
    key=["N"],
    prune_configs_by={"early_config_prune": prune_by_size},
)
@triton.jit
def tuned_copy(X, Y, Marker, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offsets, tl.load(X + offsets, offsets < N, 0), offsets < N)
    tl.store(Marker, BLOCK)


@triton.jit
def specialized_copy(X, Y, N, OFFSET, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, offsets < N, 0)
    tl.store(Y + offsets, values + (OFFSET % 97), offsets < N)


@triton.jit(do_not_specialize=["OFFSET"])
def unspecialized_copy(X, Y, N, OFFSET, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, offsets < N, 0)
    tl.store(Y + offsets, values + (OFFSET % 97), offsets < N)


def align32_strategy(value):
    return (
        0
        if value == 0
        else (1 << (value - 1).bit_length())
        if value < 32
        else ((value + 31) // 32) * 32
    )


def log2_strategy(value):
    return 1 << (value - 1).bit_length()


@triton.jit(do_not_specialize=["N"])
def bucket_copy(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offsets, tl.load(X + offsets, offsets < N, 0), offsets < N)


class BucketTuner(triton.runtime.Autotuner):
    """Small LibTuner analogue: count resolver entries, cache strategy buckets."""

    def __init__(self, strategy):
        super().__init__(
            bucket_copy,
            bucket_copy.arg_names,
            [triton.Config({"BLOCK": 64})],
            ["N"],
            None,
            None,
        )
        self.strategy = [strategy]
        self.evaluations = 0
        self.buckets = set()

    def run(self, *args, **kwargs):
        values = {**dict(zip(self.arg_names, args)), **kwargs}
        self.evaluations += 1
        self.buckets.add(self.strategy[0](values["N"]))
        return super().run(*args, **kwargs)


def zero_output(args):
    args["Y"].zero_()


@triton.autotune(
    configs=[triton.Config({"BLOCK": 64}, pre_hook=zero_output)],
    key=["N"],
    reset_to_zero=["Y"],
)
@triton.jit
def atomic_copy(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.atomic_add(Y + offsets, tl.load(X + offsets, offsets < N, 0), offsets < N)


@triton.autotune(
    configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 128})],
    key=["N"],
    prune_configs_by={"early_config_prune": prune_by_size},
)
@triton.heuristics({"EVEN": lambda args: args["BLOCK"] > 0})
@triton.jit
def heuristic_copy(X, Y, Marker, N, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offsets, tl.load(X + offsets, offsets < N, 0), offsets < N)
    tl.store(Marker, BLOCK + (0 if EVEN else 1))


def prune_block16(configs, named_args, **kwargs):
    return [c for c in configs if c.kwargs["BLOCK"] == 16]


def prune_block128(configs, named_args, **kwargs):
    return [c for c in configs if c.kwargs["BLOCK"] == 128]


# Share both the JIT and tuning keys, but require different exact callbacks.
lineage_block16 = triton.autotune(
    configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 128})],
    key=["N"],
    prune_configs_by={"early_config_prune": prune_block16},
)(heuristic_copy.fn)
lineage_block128 = triton.autotune(
    configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 128})],
    key=["N"],
    prune_configs_by={"early_config_prune": prune_block128},
)(heuristic_copy.fn)


@triton.heuristics({"EVEN": lambda args: args["BLOCK"] > 0})
@triton.jit
def effect_atomic_copy(X, Y, N, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        tl.atomic_add(Y + offsets, tl.load(X + offsets, offsets < N, 0), offsets < N)


reset_atomic_copy = triton.autotune(
    configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 128})],
    key=["N"],
    reset_to_zero=["Y"],
)(effect_atomic_copy)
restore_atomic_copy = triton.autotune(
    configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 128})],
    key=["N"],
    restore_value=["Y"],
)(effect_atomic_copy)


class AutotunePlanDispatchTest(unittest.TestCase):
    def test_autotune_dynamic_config_switch(self):
        @trident.jit(dynamic=True)
        def compiled(x):
            n = x.numel()
            y = torch.empty_like(x)
            marker = torch.empty((), device=x.device, dtype=torch.int32)
            tuned_copy[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](x, y, marker, n)
            return y, marker

        def check():
            for n in (16, 4096, 32, 4096):
                x = torch.randn(n, device="cuda")
                y, marker = compiled(x)
                torch.testing.assert_close(y, x)
                self.assertEqual(marker.item(), 16 if n <= 32 else 128)
            self.assertEqual(len(compiled._sub_modules), 1)
            tuner = compiled._plan_tables[0].raw_function
            selected = {
                key[0]: config.kwargs["BLOCK"] for key, config in tuner.cache.items()
            }
            self.assertEqual(selected[16], 16)
            self.assertEqual(selected[4096], 128)
            text = str(compiled._sub_modules[0])
            self.assertIn("kernel_plan_launch", text)

        assert_no_cuda_leak(
            self, check, torch.device("cuda", torch.cuda.current_device())
        )

    def test_multiple_autotuners_same_jit_fn_distinct_pruners(self):
        @trident.jit(dynamic=True)
        def compiled(x):
            n = x.numel()
            y16 = torch.empty_like(x)
            y128 = torch.empty_like(x)
            marker16 = torch.empty((), device=x.device, dtype=torch.int32)
            marker128 = torch.empty((), device=x.device, dtype=torch.int32)
            lineage_block16[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](
                x, y16, marker16, n
            )
            lineage_block128[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](
                x, y128, marker128, n
            )
            return y16, y128, marker16, marker128

        for n in (16, 256, 16, 256):
            x = torch.randn(n, device="cuda")
            y16, y128, marker16, marker128 = compiled(x)
            torch.testing.assert_close(y16, x)
            torch.testing.assert_close(y128, x)
            self.assertEqual(marker16.item(), 16)
            self.assertEqual(marker128.item(), 128)
        self.assertEqual(len(compiled._sub_modules), 1)
        sources = [resolve_source_tuner(p.raw_function) for p in compiled._plan_tables]
        self.assertEqual(
            {id(source) for source in sources},
            {id(lineage_block16), id(lineage_block128)},
        )
        for plan in compiled._plan_tables:
            self.assertTrue(all(c.kwargs["EVEN"] for c in plan.raw_function.configs))

    def _check_benchmark_effect(self, tuner, cold_initial):
        global benchmark_effect_kernel
        benchmark_effect_kernel = tuner

        @trident.jit(dynamic=True)
        def compiled(x, y):
            n = x.numel()
            benchmark_effect_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](
                x, y, n
            )
            return y

        original_resolve = KernelPlanResolver.resolve
        results = []

        def capture_result(resolver, *args):
            result = original_resolve(resolver, *args)
            # Retain only the flag, never invocation tensors or callbacks.
            results.append(result[7])
            return result

        # Each size has a new tuning key and must benchmark both configurations.
        with patch.object(KernelPlanResolver, "resolve", capture_result):
            for n in (64, 256):
                x = torch.randn(n, device="cuda")
                eager_y = torch.full_like(x, 42)
                tuner[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](x, eager_y, n)
                torch.testing.assert_close(eager_y, cold_initial + x)
                y = torch.full_like(x, 42)
                torch.testing.assert_close(compiled(x, y), eager_y)
                plan = compiled._plan_tables[0]
                self.assertEqual(len(plan.raw_function.configs_timings), 2)
                self.assertIs(resolve_source_tuner(plan.raw_function), tuner)
                count = len(results)
                for _ in range(2):
                    y.fill_(42)
                    eager_y.fill_(42)
                    tuner[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](x, eager_y, n)
                    torch.testing.assert_close(eager_y, 42 + x)
                    torch.testing.assert_close(compiled(x, y), eager_y)
                    self.assertEqual(len(results), count)
        self.assertEqual(results, [False, False])
        self.assertEqual(len(compiled._sub_modules), 1)

    def test_reset_to_zero_only_during_cold_benchmarking(self):
        self._check_benchmark_effect(reset_atomic_copy, 0)

    def test_restore_value_only_during_cold_benchmarking(self):
        self._check_benchmark_effect(restore_atomic_copy, 42)

    def test_launch_hooks_select_python_and_execute_on_warm_dispatch(self):
        for name in ("launch_enter_hook", "launch_exit_hook"):
            for use_chain in (True, False):
                with self.subTest(hook=name, chain=use_chain):

                    @trident.jit(dynamic=True)
                    def compiled(x):
                        n = x.numel()
                        y = torch.empty_like(x)
                        specialized_copy[(triton.cdiv(n, 64),)](x, y, n, 100, BLOCK=64)
                        return y

                    calls = []
                    flags = []
                    original_resolve = KernelPlanResolver.resolve

                    def launch_hook(*args):
                        calls.append(None)

                    def capture_result(resolver, *args):
                        result = original_resolve(resolver, *args)
                        flags.append(result[7])
                        return result

                    enter = triton.knobs.HookChain()
                    exit = triton.knobs.HookChain()
                    hook = enter if name == "launch_enter_hook" else exit
                    if use_chain:
                        hook.add(launch_hook)
                    elif name == "launch_enter_hook":
                        enter = launch_hook
                    else:
                        exit = launch_hook
                    with (
                        patch.object(triton.knobs.runtime, "launch_enter_hook", enter),
                        patch.object(triton.knobs.runtime, "launch_exit_hook", exit),
                        patch.object(KernelPlanResolver, "resolve", capture_result),
                    ):
                        x = torch.randn(64, device="cuda")
                        torch.testing.assert_close(compiled(x), x + 3)
                        self.assertEqual(flags, [True])
                        before = len(calls)
                        torch.testing.assert_close(compiled(x), x + 3)
                        self.assertEqual(len(calls), before + 1)
                        self.assertEqual(flags, [True])

    def test_empty_launch_hook_chains_allow_cpp_dispatch(self):
        @trident.jit(dynamic=True)
        def compiled(x):
            n = x.numel()
            y = torch.empty_like(x)
            specialized_copy[(triton.cdiv(n, 64),)](x, y, n, 100, BLOCK=64)
            return y

        original_resolve = KernelPlanResolver.resolve
        flags = []

        def capture_result(resolver, *args):
            result = original_resolve(resolver, *args)
            flags.append(result[7])
            self.assertIsNone(result[8])
            return result

        with (
            patch.object(
                triton.knobs.runtime, "launch_enter_hook", triton.knobs.HookChain()
            ),
            patch.object(
                triton.knobs.runtime, "launch_exit_hook", triton.knobs.HookChain()
            ),
            patch.object(KernelPlanResolver, "resolve", capture_result),
        ):
            x = torch.randn(64, device="cuda")
            for _ in range(3):
                torch.testing.assert_close(compiled(x), x + 3)
            self.assertEqual(flags, [False])

    def test_libtuner_strategy_buckets(self):
        for strategy, sizes in (
            (align32_strategy, (33, 64, 65)),
            (log2_strategy, (17, 31, 33)),
        ):
            global bucket_tuner
            bucket_tuner = BucketTuner(strategy)

            @trident.jit(dynamic=True)
            def compiled(x):
                n = x.numel()
                y = torch.empty_like(x)
                bucket_tuner[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](x, y, n)
                return y

            def check():
                x = torch.randn(sizes[0], device="cuda")
                torch.testing.assert_close(compiled(x), x)
                count = bucket_tuner.evaluations
                x = torch.randn(sizes[1], device="cuda")
                torch.testing.assert_close(compiled(x), x)
                self.assertEqual(bucket_tuner.evaluations, count)
                new_bucket = strategy(sizes[2]) not in bucket_tuner.buckets
                x = torch.randn(sizes[2], device="cuda")
                torch.testing.assert_close(compiled(x), x)
                self.assertEqual(bucket_tuner.evaluations, count + int(new_bucket))
                self.assertEqual(len(compiled._sub_modules), 1)

            assert_no_cuda_leak(
                self, check, torch.device("cuda", torch.cuda.current_device())
            )

    def test_autotune_with_heuristics_and_prune_configs(self):
        @trident.jit(dynamic=True)
        def compiled(x):
            n = x.numel()
            y = torch.empty_like(x)
            marker = torch.empty((), device=x.device, dtype=torch.int32)
            heuristic_copy[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](
                x, y, marker, n
            )
            return y, marker

        def check():
            for n in (16, 256, 16, 256):
                x = torch.randn(n, device="cuda")
                y, marker = compiled(x)
                torch.testing.assert_close(y, x)
                self.assertEqual(marker.item(), 16 if n == 16 else 128)
            self.assertEqual(len(compiled._sub_modules), 1)

        assert_no_cuda_leak(
            self, check, torch.device("cuda", torch.cuda.current_device())
        )

    def test_autotune_config_pre_hook_and_reset_to_zero(self):
        @trident.jit(dynamic=True)
        def compiled(x, y):
            n = x.numel()
            atomic_copy[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](x, y, n)
            return y

        def check():
            for n in (64, 65, 256):
                x = torch.randn(n, device="cuda")
                y = torch.full_like(x, 42)
                for _ in range(3):
                    torch.testing.assert_close(compiled(x, y), x)
            self.assertEqual(len(compiled._sub_modules), 1)

        assert_no_cuda_leak(
            self, check, torch.device("cuda", torch.cuda.current_device())
        )

    def test_miss_error_message_and_cleanup(self):
        @trident.jit(dynamic=True)
        def compiled(x):
            n = x.numel()
            y = torch.empty_like(x)
            specialized_copy[(triton.cdiv(n, 64),)](x, y, n, 100, BLOCK=64)
            return y

        def check():
            x = torch.randn(64, device="cuda")
            torch.testing.assert_close(compiled(x), x + 3)
            with patch.object(
                KernelPlanResolver,
                "resolve",
                side_effect=RuntimeError("plan resolver failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "plan resolver failure"):
                    compiled(torch.randn(65, device="cuda"))
            torch.testing.assert_close(compiled(x), x + 3)
            self.assertEqual(len(compiled._sub_modules), 1)

        assert_no_cuda_leak(
            self, check, torch.device("cuda", torch.cuda.current_device())
        )

    def test_layer2_specializations_single_submodule(self):
        # Derive kernel scalars from symbolic shapes: Python int inputs are
        # specialized by torch.export independently of runtime kernel dispatch.
        for kernel in (specialized_copy, unspecialized_copy):
            global specialization_kernel
            specialization_kernel = kernel

            @trident.jit(dynamic=True)
            def compiled(x):
                n = x.numel() - 63
                offset = (n - 64) ** 2 * (2**32 + 7 - 100) + 100
                y = torch.zeros_like(x)
                specialization_kernel[(triton.cdiv(n, 64),)](x, y, n, offset, BLOCK=64)
                return y

            def check():
                for n, shift in ((64, 0), (65, 0), (65, 1), (1, 0), (64, 0)):
                    base = torch.randn(n + 63 + shift, device="cuda")
                    x = base[shift:]
                    offset = (n - 64) ** 2 * (2**32 + 7 - 100) + 100
                    expected = torch.zeros_like(x)
                    expected[:n] = x[:n] + offset % 97
                    for _ in range(2):
                        torch.testing.assert_close(compiled(x), expected)
                self.assertEqual(len(compiled._sub_modules), 1)

            assert_no_cuda_leak(
                self, check, torch.device("cuda", torch.cuda.current_device())
            )


if __name__ == "__main__":
    unittest.main()
