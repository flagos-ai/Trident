# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Core E2E tests for dynamic Triton dispatch and GPU module lifecycle."""

import gc
import unittest

import torch
import trident
import triton
import triton.language as tl
import tvm_ffi as runtime


def align32(value):
    if value == 0:
        return 0
    if value <= 32:
        return 1 << (value - 1).bit_length()
    return (value + 31) // 32 * 32


class StableTuner(triton.runtime.autotuner.Autotuner):
    _strategy_table = {"default": lambda v: v, "align32": align32}

    def __init__(self, fn, configs):
        super().__init__(fn, fn.arg_names, configs, ["N"], None, None)
        self.strategy = [align32]

    def get_key(self, kwargs):
        return (align32(kwargs["N"]),) + tuple(
            str(v.dtype) for v in kwargs.values() if hasattr(v, "dtype")
        )

    def run(self, *args, **kwargs):
        values = {**dict(zip(self.arg_names, args)), **kwargs}
        key = self.get_key(values)
        if key not in self.cache:
            idx = int(values["N"] > 2000) if len(self.configs) > 1 else 0
            self.cache[key] = self.configs[idx]
        self.best_config = self.cache[key]
        return self.fn.run(*args, **kwargs, **self.best_config.all_kwargs())


def prune_copy(configs, named_args, **kwargs):
    n = named_args["N"]
    return [c for c in configs if c.kwargs["BLOCK"] == (16 if n <= 32 else 128)]


@triton.autotune(
    configs=[triton.Config({"BLOCK": 16}), triton.Config({"BLOCK": 128})],
    key=["N"],
    prune_configs_by={"early_config_prune": prune_copy},
)
@triton.jit
def copy_kernel(X, Y, Marker, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offsets, tl.load(X + offsets, offsets < N, 0), offsets < N)
    tl.store(Marker, BLOCK)


@triton.jit
def strided_copy_kernel(X, Y, N, STRIDE_X, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < N
    tl.store(Y + offsets, tl.load(X + offsets * STRIDE_X, mask=mask), mask=mask)


three_copy = StableTuner(
    copy_kernel.fn, [triton.Config({"BLOCK": 512}), triton.Config({"BLOCK": 256})]
)


def tuned_copy(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    three_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


def pruned_copy(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    copy_kernel[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


def strided_copy(x, step):
    y = torch.empty(16, device=x.device, dtype=x.dtype)
    strided_copy_kernel[(1,)](x, y, 16, step.numel() - 2, BLOCK=16)
    return y


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TritonDispatchTest(unittest.TestCase):
    def test_tuned_dynamic_routing_and_gc_unload(self):
        stats = runtime.get_global_func("trident.runtime.kernel_resource_stats")
        gc.collect()
        before = stats()

        compiled = trident.jit(tuned_copy)
        for n, routes, bodies in (
            (1266, 1, 1),
            (1248, 2, 2),
            (1264, 3, 2),
            (2048, 4, 3),
        ):
            x = torch.arange(n, device="cuda", dtype=torch.float32)
            y, marker = compiled(x)
            torch.testing.assert_close(y, x)
            self.assertEqual(marker.item(), 256 if n == 2048 else 512)
            version = compiled._dispatch_sites[0].active_function_version
            self.assertEqual(
                (len(version.routes), len(version.bodies)), (routes, bodies)
            )
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertNotIn("gpu.binary", str(compiled._sub_modules[0]))

        torch.cuda.synchronize()
        loads = stats()["modules_loaded"] - before["modules_loaded"]
        self.assertGreater(loads, 0)
        del compiled, version
        gc.collect()
        self.assertEqual(
            stats()["modules_unloaded"] - before["modules_unloaded"], loads
        )

    def test_bare_jit_alignment_and_dynamic_stride(self):
        compiled = trident.jit(strided_copy)
        buf = torch.arange(512, device="cuda", dtype=torch.float32)
        for x, stride in ((buf, 1), (buf, 15), (buf, 16), (buf[1:], 1), (buf, 1)):
            out = compiled(x, torch.empty(stride + 2, device="cuda"))
            torch.testing.assert_close(out, x[: 16 * stride : stride])
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertIsNone(compiled._dispatch_sites[0].source_tuner)

    def test_pruned_autotune_splits_hosts(self):
        compiled = trident.jit(pruned_copy)
        for n in (16, 4096, 16, 4096):
            x = torch.arange(n, device="cuda", dtype=torch.float32)
            y, marker = compiled(x)
            torch.testing.assert_close(y, x)
            self.assertEqual(marker.item(), 16 if n <= 32 else 128)
        self.assertEqual(compiled._host_jit_count, 2)


if __name__ == "__main__":
    unittest.main()
