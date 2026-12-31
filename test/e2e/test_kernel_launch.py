# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Mutation-only Triton launches return a None payload."""

import unittest
from unittest.mock import patch

import torch
import trident
import triton
import triton.language as tl
from trident.core import ir

from test.support.cuda import assert_no_cuda_leak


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
def store_unsigned(output, value: tl.uint8):
    tl.store(output, value)


@triton.jit
def store_inferred(output, value):
    tl.store(output, value)


class KernelLaunchTest(unittest.TestCase):
    def test_inferred_i64_routes_i32(self):
        @trident.jit
        def compiled(x):
            output = torch.empty_like(x)
            store_inferred[(1,)](output, x.numel() * (1 << 29))
            return output

        # Both values are divisible by 16. Only the inferred width changes.
        wide = torch.empty(6, dtype=torch.int64, device="cuda")
        self.assertEqual(compiled(wide)[0].item(), 6 << 29)
        self.assertEqual(len(compiled._dispatch_sites), 1)
        site = compiled._dispatch_sites[0]
        self.assertIsNone(site.source_tuner)
        self.assertEqual(compiled(wide[:2])[0].item(), 2 << 29)
        self.assertEqual(compiled(wide[:2])[0].item(), 2 << 29)
        self.assertEqual(compiled(wide)[0].item(), 6 << 29)
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertEqual(compiled._host_capture_count, 1)
        self.assertEqual(site.fallback_call_count, 1)
        version = site.active_function_version
        self.assertEqual(len(version.routes), 2)
        abi_ids = {
            site.layout_catalog.resolve(rec.layout)[0]
            for rec in version.routes.values()
        }
        self.assertEqual(abi_ids, {0, -1})

    def test_default_dtype_intermediate(self):
        @trident.jit
        def compiled(x):
            n = x.numel()
            output = torch.empty((1,), device=x.device)
            store_unsigned[(1,)](output, n)
            return output

        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float32)
        x = torch.empty(8, device="cuda")
        out_f32 = compiled(x)
        self.assertEqual((out_f32.dtype, out_f32.item()), (torch.float32, 8))
        self.assertEqual(compiled(x).item(), 8)
        site = compiled._dispatch_sites[0]
        self.assertIsNone(site.source_tuner)
        self.assertEqual(site.fallback_call_count, 0)
        torch.set_default_dtype(torch.float64)
        out_f64 = compiled(x)
        self.assertEqual((out_f64.dtype, out_f64.item()), (torch.float64, 8))
        self.assertEqual(compiled(x).item(), 8)
        torch.set_default_dtype(torch.float32)
        self.assertEqual(compiled(x).dtype, torch.float32)
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertEqual(site.fallback_call_count, 1)
        self.assertEqual(len(site.active_function_version.routes), 2)

    def test_unsigned_scalar(self):
        @trident.jit
        def compiled(x):
            output = torch.empty_like(x)
            store_unsigned[(1,)](output, x.numel() - 3)
            return output

        for value in (8, 200):
            x = torch.empty(value + 3, device="cuda")
            self.assertEqual(compiled(x)[0].item(), value)
        site = compiled._dispatch_sites[0]
        self.assertEqual(site.fallback_call_count, 0)
        source = str(compiled._sub_modules[0])
        self.assertIn("is_unsigned = true", source)
        self.assertIn("min_value = 0, max_value = 255", source)
        # Out-of-domain negative value takes non-learning fallback without poisoning routes.
        neg = torch.empty(2, device="cuda")
        eager = torch.empty_like(neg)
        store_unsigned[(1,)](eager, neg.numel() - 3)
        self.assertEqual(compiled(neg)[0].item(), eager[0].item())
        self.assertEqual(site.fallback_call_count, 1)
        self.assertEqual(len(site.active_function_version.routes), 1)
        self.assertEqual(compiled._host_jit_count, 1)

    def test_cleanup_after_rejection(self) -> None:
        @trident.jit
        def compiled(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            temporary = value.clone()
            increment_kernel[(1, 1, 1)](temporary, BLOCK=64)
            value.add_(1)
            return temporary, temporary

        reject_first = True

        def check() -> None:
            nonlocal reject_first
            value = torch.zeros(64, device="cuda")
            if reject_first:
                # Build the first specialization, then make its dynamic launch
                # reject every non-null user-space pointer. This exercises
                # rejection after clone, independent of Dynamo's earlier guards.
                compiled(value)
                launches: list[ir.Operation] = []

                def collect(operation: ir.Operation) -> ir.WalkResult:
                    if operation.name == "tvm_ffi_api.dynamic_kernel_launch":
                        launches.append(operation)
                    return ir.WalkResult.ADVANCE

                with compiled.ctx:
                    module, *_ = compiled._sub_modules
                    module.operation.walk(collect)
                    self.assertEqual(len(launches), 1)
                    [launch] = launches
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
        import trident.backend as backend

        hosts = []
        original = backend.ExecutionEngine

        def capture(module, **kwargs):
            hosts.append(str(module))
            return original(module, **kwargs)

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
        with patch.object(backend, "ExecutionEngine", side_effect=capture):
            assert_no_cuda_leak(self, check, device)
        self.assertEqual(len(shift._dispatch_sites), 2)
        self.assertTrue(
            all(site.source_tuner is None for site in shift._dispatch_sites)
        )
        self.assertTrue(
            all(site.fallback_call_count == 0 for site in shift._dispatch_sites)
        )
        self.assertEqual(shift._kernel_load_count, 2)
        self.assertEqual(len(hosts), 2)
        for host in hosts:
            self.assertIn("trident_route_lookup_v3", host)
            self.assertIn("__trident_load_kernel", host)
        for module in shift._sub_modules:
            self.assertEqual(str(module).count("gpu.binary @"), 0)
