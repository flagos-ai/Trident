# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Dynamic Triton routes and direct Python fallback on a single host."""

import unittest

import torch
import trident
import triton
import triton.language as tl
from trident.core import ir, passmanager


def prune_copy(configs, named_args, **kwargs):
    n = {**named_args, **kwargs}["N"]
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


def copy_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    copy_kernel[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


class DispatchTestCase(unittest.TestCase):
    def assert_unrouted_fallback(self, compiled, calls):
        self.assertEqual(compiled._host_capture_count, 1)
        self.assertEqual(compiled._host_jit_count, 1)
        [module] = compiled._sub_modules
        [site] = compiled._dispatch_sites
        self.assertIsNone(site.function_route_spec)
        self.assertIsNone(site.active_function_version)
        self.assertEqual(site.fallback_call_count, calls)
        self.assertIsNone(compiled._pending_dispatch_update)
        self.assertIsNone(compiled._pending_fallback_error)
        source = str(module)
        self.assertIn(f'tvm_ffi_api.global.call "{site.fallback_name}"', source)
        self.assertNotIn("tvm_ffi_api.triton_dispatch", source)
        return source

    def assert_direct_fallback(self, compiled, calls):
        source = self.assert_unrouted_fallback(compiled, calls)
        self.assertNotIn("gpu.binary", source)

    def assert_static_launch(self, compiled, calls):
        source = self.assert_unrouted_fallback(compiled, calls)
        self.assertIn("gpu.binary", source)
        self.assertIn("tvm_ffi_api.kernel_launch", source)


class DirectFallbackTest(DispatchTestCase):
    def test_pruned_copy_both_orders(self):
        for order in ((16, 4096, 16, 4096), (4096, 16, 4096, 16)):
            compiled = trident.jit(copy_wrapper)
            for index, n in enumerate(order):
                x = torch.arange(n, device="cuda", dtype=torch.float32)
                y, marker = compiled(x)
                torch.testing.assert_close(y, x)
                self.assertEqual(marker.item(), 16 if n <= 32 else 128)
                self.assert_direct_fallback(compiled, index)
                if index < 2:
                    source = str(compiled._sub_modules[0])
                    self.assertIn("@main_0", source)
                    self.assertNotIn("PlanTable", source)
                    self.assertNotIn("get_key", source)
                    with compiled.ctx:
                        lowered = compiled._sub_modules[0].operation.clone().opview
                        for op in lowered.body.operations:
                            if op.operation.name == "tvm_ffi_api.func":
                                op.operation.attributes["sym_visibility"] = (
                                    ir.StringAttr.get("public")
                                )
                        passmanager.PassManager.parse(
                            "builtin.module(trident-lowering-pipeline)"
                        ).run(lowered.operation)
                        lowered_text = str(lowered)
                        self.assertIn("main_0", lowered_text)
                        self.assertNotIn("tvm_ffi_api.triton_dispatch", lowered_text)
                        self.assertNotIn("get_key", lowered_text)

    def test_callback_exception(self):
        compiled = trident.jit(copy_wrapper)
        x = torch.arange(16, device="cuda", dtype=torch.float32)
        compiled(x)
        site = compiled._dispatch_sites[0]
        original = site.source_tuner

        class FailingEntry:
            def __getattr__(self, name):
                return getattr(original, name)

            def __getitem__(self, grid):
                def fail(**kwargs):
                    raise RuntimeError("intentional callback failure")

                return fail

        site.source_tuner = FailingEntry()
        try:
            with self.assertRaisesRegex(RuntimeError, "intentional callback failure"):
                compiled(torch.zeros(4096, device="cuda"))
        finally:
            site.source_tuner = original
        y, marker = compiled(x)
        torch.testing.assert_close(y, x)
        self.assertEqual(marker.item(), 16)
        self.assert_direct_fallback(compiled, 2)


def align32(value):
    return (
        0
        if value == 0
        else 1 << (value - 1).bit_length()
        if value <= 32
        else (value + 31) // 32 * 32
    )


class StableTuner(triton.runtime.autotuner.Autotuner):
    """Deterministic registry-backed tuner with the native config/JIT caches."""

    _strategy_table = {
        "default": lambda value: value,
        "align32": align32,
    }

    def __init__(self, fn, strategy=None, block=512):
        super().__init__(
            fn, fn.arg_names, [triton.Config({"BLOCK": block})], ["N"], None, None
        )
        self.strategy = [strategy]
        self.benchmark_count = 0

    def get_key(self, kwargs):
        return tuple(
            s(kwargs[k]) if s else kwargs[k]
            for k, s in zip(self.keys, self.strategy, strict=True)
        ) + tuple(str(v.dtype) for v in kwargs.values() if hasattr(v, "dtype"))

    def run(self, *args, **kwargs):
        values = {**dict(zip(self.arg_names, args)), **kwargs}
        key = self.get_key(values)
        if key not in self.cache:
            self.benchmark_count += 1
            self.cache[key] = self.configs[0]
        self.best_config = self.cache[key]
        return self.fn.run(*args, **kwargs, **self.best_config.all_kwargs())


stable_copy = StableTuner(copy_kernel.fn, align32)
exact_copy = StableTuner(copy_kernel.fn)


def stable_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    stable_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


def exact_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    exact_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


@triton.jit
def increment_dynamic(X, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(X + offsets, tl.load(X + offsets, offsets < N, 0) + 1, offsets < N)


stable_increment = StableTuner(increment_dynamic, align32)


def routed_increment_wrapper(x):
    stable_increment[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, x.numel()
    )


def increment_wrapper(x):
    increment_dynamic[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, x.numel(), BLOCK=16
    )


@triton.jit
def annotated_tiles_kernel(X, Y, n_tiles: tl.int32, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(X + offsets, offsets < n_tiles, 0)
    tl.store(Y + offsets, values + n_tiles, offsets <= n_tiles)


def annotated_tiles_wrapper(x):
    y = torch.empty_like(x)
    # Start with shape two: capture specializes tensor dimensions of size one.
    # Match FlagGems pointwise launches so Dynamo creates a single-config Autotuner.
    annotated_tiles_kernel[(1,)](x, y, x.numel() - 1, BLOCK=16, num_warps=4)
    return y


class DispatchCacheTest(DispatchTestCase):
    def test_annotated_equal_to_one(self):
        compiled = trident.jit(annotated_tiles_wrapper)
        for n_tiles, fallback_count in ((1, 0), (1, 0), (2, 1), (3, 2), (1, 2)):
            with self.subTest(n_tiles=n_tiles, fallback_count=fallback_count):
                x = torch.arange(n_tiles + 1, device="cuda", dtype=torch.float32)
                expected = x + n_tiles
                expected[-1] = n_tiles
                torch.testing.assert_close(compiled(x), expected)
                self.assert_static_launch(compiled, fallback_count)

    def check_copy(self, compiled, n):
        x = torch.arange(n, device="cuda", dtype=torch.float32)
        y, marker = compiled(x)
        torch.testing.assert_close(y, x)
        self.assertEqual(marker.item(), 512)

    def test_bucket_and_jit_classes(self):
        compiled = trident.jit(stable_wrapper)
        self.check_copy(compiled, 48)
        benchmarks = stable_copy.benchmark_count
        self.check_copy(compiled, 64)
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertEqual(compiled._dispatch_sites[0].fallback_call_count, 0)
        self.check_copy(compiled, 49)
        self.assertEqual(stable_copy.benchmark_count, benchmarks)
        self.check_copy(compiled, 50)
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertEqual(compiled._dispatch_sites[0].fallback_call_count, 1)

    def test_exact_key_body_sharing(self):
        compiled = trident.jit(exact_wrapper)
        for n in (16, 32, 16, 32):
            self.check_copy(compiled, n)
        site = compiled._dispatch_sites[0]
        self.assertEqual(site.fallback_call_count, 1)
        self.assertEqual(site.function_route_spec.fields[0].strategy, "exact")
        version = site.active_function_version
        self.assertEqual(len(version.routes), 2)
        self.assertEqual(len(version.bodies), 1)
        self.assertEqual(len(version.resources), 1)
        first, second = version.routes.values()
        self.assertIs(first, second)
        self.assertNotIn("gpu.binary @", str(compiled._sub_modules[0]))
        self.check_copy(compiled, 24)
        self.assertEqual(site.fallback_call_count, 2)
        self.assertEqual(len(version.routes), 3)
        self.assertEqual(compiled._host_jit_count, 1)

    def test_existing_caches(self):
        x = torch.arange(512, device="cuda", dtype=torch.float32)
        exact_wrapper(x)
        compiled = trident.jit(exact_wrapper)
        self.check_copy(compiled, 64)
        benchmarks = exact_copy.benchmark_count
        device = triton.runtime.driver.active.get_current_device()
        cache = exact_copy.fn.device_caches[device][0]
        kernels = set(cache)
        self.check_copy(compiled, 512)
        self.assertEqual(exact_copy.benchmark_count, benchmarks)
        self.assertEqual(set(cache), kernels)
        self.check_copy(compiled, 512)
        self.assertEqual(compiled._dispatch_sites[0].fallback_call_count, 1)
        self.assertEqual(compiled._host_jit_count, 1)

    def test_side_effects_and_alignment(self):
        compiled = trident.jit(increment_wrapper)
        for n, calls in ((16, 0), (17, 1), (16, 1), (17, 2)):
            x = torch.zeros(n, device="cuda")
            compiled(x)
            torch.testing.assert_close(x, torch.ones_like(x))
            self.assert_static_launch(compiled, calls)
        aligned = torch.zeros(17, device="cuda")
        compiled(aligned[:16])
        self.assert_static_launch(compiled, 2)
        compiled(aligned[1:17])
        torch.testing.assert_close(
            aligned,
            torch.tensor([1] + [2] * 15 + [1], device="cuda", dtype=aligned.dtype),
        )
        self.assert_static_launch(compiled, 3)


class DispatchCleanupTest(unittest.TestCase):
    def test_callback_cuda_cleanup(self):
        from test.support.cuda import assert_no_cuda_leak

        compiled = trident.jit(copy_wrapper)
        compiled(torch.zeros(16, device="cuda"))
        site = compiled._dispatch_sites[0]
        original = site.source_tuner

        class Failure:
            def __getattr__(self, name):
                return getattr(original, name)

            def __getitem__(self, grid):
                def launch(**kwargs):
                    raise RuntimeError("intentional callback failure")

                return launch

        def check():
            site.source_tuner = Failure()
            try:
                with self.assertRaisesRegex(
                    RuntimeError, "intentional callback failure"
                ):
                    compiled(torch.zeros(4096, device="cuda"))
            finally:
                site.source_tuner = original
            x = torch.ones(16, device="cuda")
            y, _ = compiled(x)
            torch.testing.assert_close(y, x)

        assert_no_cuda_leak(
            self, check, torch.device("cuda", torch.cuda.current_device())
        )


def prune_matmul(configs, named_args, **kwargs):
    m = {**named_args, **kwargs}["M"]
    return [c for c in configs if c.kwargs["BM"] == (16 if m <= 32 else 128)]


@triton.autotune(
    configs=[
        triton.Config({"BM": 16, "BN": 32, "BK": 32}),
        triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=8),
    ],
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": prune_matmul},
)
@triton.jit
def matmul_kernel(
    A, B, C, Marker, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    accumulator = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        inner = start * BK + ks
        a = tl.load(
            A + rows[:, None] * K + inner[None, :],
            (rows[:, None] < M) & (inner[None, :] < K),
            0,
        )
        b = tl.load(
            B + inner[:, None] * N + cols[None, :],
            (inner[:, None] < K) & (cols[None, :] < N),
            0,
        )
        accumulator += tl.dot(a, b)
    tl.store(
        C + rows[:, None] * N + cols[None, :],
        accumulator,
        (rows[:, None] < M) & (cols[None, :] < N),
    )
    tl.store(Marker, BM)


def matmul_wrapper(a, b):
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    marker = torch.empty((), device=a.device, dtype=torch.int32)
    matmul_kernel[
        lambda meta: (
            triton.cdiv(meta["M"], meta["BM"]),
            triton.cdiv(meta["N"], meta["BN"]),
        )
    ](a, b, c, marker, m, n, k)
    return c, marker


class Issue22MatmulTest(DispatchTestCase):
    def test_small_and_large_first(self):
        import time

        warmups, repeats = 3, 20
        for order in ((16, 4096), (4096, 16)):
            compiled = trident.jit(matmul_wrapper)
            b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
            for index, m in enumerate(order):
                a = torch.randn(m, 512, device="cuda", dtype=torch.float16)
                torch.cuda.synchronize()
                start = time.perf_counter()
                c, marker = compiled(a, b)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                torch.testing.assert_close(c, a @ b, atol=0.03, rtol=0.01)
                self.assertEqual(marker.item(), 16 if m <= 32 else 128)
                for _ in range(warmups):
                    compiled(a, b)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(repeats):
                    compiled(a, b)
                torch.cuda.synchronize()
                latency = (time.perf_counter() - start) / repeats
                print(
                    f"Issue #22 order={order} M={m}: {'capture' if index == 0 else 'fallback'}={elapsed * 1000:.3f} ms; host JIT={compiled._last_host_jit_seconds * 1000:.3f} ms; steady={latency * 1e6:.3f} us",
                    flush=True,
                )
                calls = (index + 1) * (1 + warmups + repeats)
                self.assert_direct_fallback(compiled, calls - 1)


if __name__ == "__main__":
    unittest.main()
