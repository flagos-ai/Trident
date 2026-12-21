# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Mutation-only Triton launches return a None payload."""

import unittest
from unittest.mock import Mock

import torch
import trident
import triton
import triton.language as tl
from trident.core import ir

from test.support.cuda import assert_no_cuda_leak


@triton.jit
def inc_kernel(x, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + i, mask=i < N, other=0.0)
    tl.store(x + i, value + 1, mask=i < N)


@triton.jit
def increment_kernel(value: tl.tensor, BLOCK: tl.constexpr) -> None:
    offsets = tl.arange(0, BLOCK)
    tl.store(value + offsets, tl.load(value + offsets) + 1)


@triton.jit
def shift_kernel(value: tl.tensor, BLOCK: tl.constexpr, MODE: tl.constexpr) -> None:
    offsets = tl.arange(0, BLOCK)
    delta = 1 if MODE == "increment" else -1
    tl.store(value + offsets, tl.load(value + offsets) + delta)


@triton.jit
def scale_kernel(x, scale: tl.float32):
    tl.store(x, tl.load(x) * scale)


class KernelLaunchTest(unittest.TestCase):
    def test_int_to_float32_callback(self) -> None:
        @trident.jit
        def double(x):
            scale_kernel[(1, 1, 1)](x, 2)

        x = torch.ones(1, device="cuda")
        for expected in (2, 4):
            double(x)
            self.assertEqual(x.item(), expected)
        [site] = double._dispatch_sites
        self.assertGreater(site.fallback_call_count, 0)

    def test_single_untuned_launch(self) -> None:
        @trident.jit(dynamic=True)
        def inc(x):
            grid = (triton.cdiv(x.shape[0], 256), 1, 1)
            inc_kernel[grid](x, N=x.shape[0], BLOCK=256)

        # Only the odd length and the four-byte pointer offset miss the guards.
        for n, offset, callbacks in (
            (1024, 0, 0),
            (1024, 0, 0),
            (2048, 0, 0),
            (1025, 0, 1),
            (2048, 0, 1),
            (1024, 1, 2),
            (1024, 0, 2),
        ):
            with self.subTest(n=n, offset=offset, callbacks=callbacks):
                x = torch.zeros(n + offset, device="cuda", dtype=torch.float32)[offset:]
                self.assertEqual(x.data_ptr() % 16, 4 * offset)
                self.assertIsNone(inc(x))
                torch.testing.assert_close(x, torch.ones_like(x))
                self.assertEqual(inc._host_jit_count, 1)
                [site] = inc._dispatch_sites
                self.assertEqual(site.fallback_call_count, callbacks)

        [module] = inc._sub_modules
        self.assertIn("tvm_ffi_api.kernel_launch", str(module))

    def test_single_untuned_pre_run_hook(self) -> None:
        hook = Mock()
        inc_kernel.add_pre_run_hook(hook)
        self.addCleanup(inc_kernel.pre_run_hooks.remove, hook)

        @trident.jit(dynamic=True)
        def inc(x):
            inc_kernel[(triton.cdiv(x.shape[0], 256), 1, 1)](x, N=x.shape[0], BLOCK=256)

        x = torch.zeros(1024, device="cuda", dtype=torch.float32)
        for count in range(1, 4):
            inc(x)
            self.assertEqual(hook.call_count, count)
            torch.testing.assert_close(x, torch.full_like(x, count))

    def test_single_untuned_hooks_after_warmup(self) -> None:
        @trident.jit(dynamic=True)
        def inc(x):
            inc_kernel[(triton.cdiv(x.shape[0], 256), 1, 1)](x, N=x.shape[0], BLOCK=256)

        x = torch.zeros(1024, device="cuda", dtype=torch.float32)
        inc(x)
        [site] = inc._dispatch_sites
        runtime = triton.knobs.runtime
        pre_run, enter, exit_hook = Mock(), Mock(), Mock()
        inc_kernel.add_pre_run_hook(pre_run)
        try:
            runtime.launch_enter_hook.add(enter)
            runtime.launch_exit_hook.add(exit_hook)
            inc(x)
            torch.testing.assert_close(x, torch.full_like(x, 2))
            for hook in (pre_run, enter, exit_hook):
                hook.assert_called_once()
        finally:
            runtime.launch_exit_hook.remove(exit_hook)
            runtime.launch_enter_hook.remove(enter)
            inc_kernel.pre_run_hooks.remove(pre_run)

        fallbacks = site.fallback_call_count
        inc(x)
        torch.testing.assert_close(x, torch.full_like(x, 3))
        for hook in (pre_run, enter, exit_hook):
            hook.assert_called_once()
        self.assertEqual(site.fallback_call_count, fallbacks)
        self.assertEqual(inc._host_jit_count, 1)

    def test_single_untuned_miss_preserves_side_effects(self) -> None:
        @trident.jit(dynamic=True)
        def compiled(x):
            x.add_(2)
            inc_kernel[(triton.cdiv(x.shape[0], 256), 1, 1)](x, N=x.shape[0], BLOCK=256)
            x.mul_(3)

        for n in (1024, 1025):
            x = torch.zeros(n, device="cuda", dtype=torch.float32)
            compiled(x)
            torch.testing.assert_close(x, torch.full_like(x, 9))
        [site] = compiled._dispatch_sites
        self.assertEqual(site.fallback_call_count, 1)
        self.assertEqual(compiled._host_jit_count, 1)

    def test_cleanup_after_rejection(self) -> None:
        @trident.jit
        def compiled(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            temporary = value.clone()
            # Two independent launches exercise rejection on the static path.
            increment_kernel[(1, 1, 1)](temporary, BLOCK=64)
            increment_kernel[(1, 1, 1)](value, BLOCK=64)
            value.add_(1)
            return temporary, temporary

        reject_first = True

        def check() -> None:
            nonlocal reject_first
            value = torch.zeros(64, device="cuda")
            if reject_first:
                # Build the specialization, then make its first launch reject every
                # non-null user-space pointer. This exercises rejection after clone,
                # independent of Dynamo's earlier argument guards.
                compiled(value)
                launches: list[ir.Operation] = []

                def collect(operation: ir.Operation) -> ir.WalkResult:
                    if operation.name == "tvm_ffi_api.kernel_launch":
                        launches.append(operation)
                    return ir.WalkResult.ADVANCE

                with compiled.ctx:
                    module, *_ = compiled._sub_modules
                    module.operation.walk(collect)
                    self.assertEqual(len(launches), 2)
                    launch = launches[0]
                    _, *remaining_attributes = launch.attributes["specializations"]
                    attribute = ir.Attribute.parse(
                        "#tvm_ffi_api.variable_specialization<kind = !llvm.ptr, "
                        "divisibility = 9223372036854775808>"
                    )
                    launch.attributes["specializations"] = ir.ArrayAttr.get(
                        [attribute, *remaining_attributes]
                    )
                    compiled.executor = compiled.stub_compile()
                reject_first = False
                value.zero_()

            for phase in ("first", "cached"):
                with self.subTest(phase=phase):
                    value.zero_()
                    with self.assertRaisesRegex(RuntimeError, "GuardMatch"):
                        compiled(value)
                    # Rejection suppresses later effects and never recompiles.
                    torch.testing.assert_close(value, torch.zeros_like(value))
            self.assertEqual(len(compiled._sub_modules), 1)

        device = torch.device("cuda", torch.cuda.current_device())
        assert_no_cuda_leak(self, check, device)

    def test_no_output(self) -> None:
        @trident.jit
        def increment(value: torch.Tensor) -> None:
            increment_kernel[(1, 1, 1)](value, BLOCK=64)

        def check() -> None:
            for initial in (0.0, 2.0):
                for phase in ("warmup", "cached"):
                    with self.subTest(initial=initial, phase=phase):
                        value = torch.full((64,), initial, device="cuda")
                        self.assertIsNone(increment(value))
                        torch.testing.assert_close(
                            value, torch.full_like(value, initial + 1)
                        )
            self.assertEqual(len(increment._sub_modules), 1)
            module, *_ = increment._sub_modules
            self.assertIn("!tvm_ffi_monad.result<!tvm_ffi_abi.none>", f"{module}")

        device = torch.device("cuda", torch.cuda.current_device())
        assert_no_cuda_leak(self, check, device)

    def test_string_specialization(self) -> None:
        @trident.jit
        def shift(value: torch.Tensor, mode: str) -> None:
            shift_kernel[(1, 1, 1)](value, BLOCK=64, MODE=mode)

        def check() -> None:
            for mode, delta in (("increment", 1), ("decrement", -1)):
                for phase in ("first", "cached"):
                    with self.subTest(mode=mode, phase=phase):
                        value = torch.zeros(64, device="cuda")
                        self.assertIsNone(shift(value, mode))
                        torch.testing.assert_close(value, torch.full_like(value, delta))
            self.assertEqual(len(shift._sub_modules), 2)

        device = torch.device("cuda", torch.cuda.current_device())
        assert_no_cuda_leak(self, check, device)
