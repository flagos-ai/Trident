# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Acceptance tests for dynamic kernel launch through Host function routes.

CUDA tests exercise Host launches and GPU resource ownership. CPU native packed
error, concurrency, destruction, and partial-init coverage lives alongside these
in test.unit.test_function_map_runtime; unavailable CUDA is explicitly skipped.
"""

import gc
import sys
import unittest
import weakref
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import trident
import triton
import triton.language as tl
import tvm_ffi as runtime
from trident.backend import install_observation
from trident.triton_dispatch import (
    IntegerClassification,
    TensorClassification,
    ArgSchema,
    KernelRecord,
    KernelLaunchSpec,
    compute_route_key,
)

from test.e2e.test_multibranch_launch import (
    StableTuner,
    align32,
    copy_kernel,
    increment_dynamic,
    matmul_kernel,
    routed_increment_wrapper,
    stable_wrapper,
)


class ThreeBodyTuner(StableTuner):
    """Keep the real binder/cache, but choose the configuration deterministically."""

    def __init__(self, fn):
        super().__init__(fn, align32)
        self.configs = [triton.Config({"BLOCK": 512}), triton.Config({"BLOCK": 256})]

    def run(self, *args, **kwargs):
        values = {**dict(zip(self.arg_names, args)), **kwargs}
        key = self.get_key(values)
        self.cache[key] = self.configs[int(values["N"] > 2000)]
        return super().run(*args, **kwargs)


@triton.jit
def config_kernel(Y, N, VALUE: tl.uint8, BLOCK: tl.constexpr):
    tl.store(Y, VALUE + N)


config_tuner = ThreeBodyTuner(config_kernel)
config_tuner.configs = [
    triton.Config({"BLOCK": 512, "VALUE": 200}),
    triton.Config({"BLOCK": 256, "VALUE": 201}),
]


def config_wrapper(x):
    y = torch.empty_like(x)
    config_tuner[(1,)](y, x.numel())
    return y


three_copy = ThreeBodyTuner(copy_kernel.fn)
three_increment = ThreeBodyTuner(increment_dynamic)
dynamic_increment = StableTuner(increment_dynamic, align32, block=16)


@triton.jit
def reduction_kernel(X, Y, N, BLOCK: tl.constexpr):
    indices = tl.arange(0, BLOCK)
    tl.store(Y, tl.sum(tl.load(X + indices, indices < N, 0), axis=0))


reduction = StableTuner(reduction_kernel, align32, block=1024)
cluster_increment = StableTuner(increment_dynamic, align32)
cluster_increment.configs = [triton.Config({"BLOCK": 512}, num_ctas=2)]


def reduce_wrapper(x):
    y = torch.empty((1,), device=x.device, dtype=x.dtype)
    reduction[(1,)](x, y, x.numel())
    return y


def cluster_wrapper(x):
    cluster_increment[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, x.numel()
    )
    return x


def size_holder(value):
    # A dynamic shape with just one byte of storage, even for large route keys.
    return torch.empty_strided((value,), (0,), device="cuda", dtype=torch.int8)


@triton.jit
def add_keys_kernel(X, Y, A, B, C, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, 0)
    tl.store(Y + offsets, x + A + B + C, offsets < N)


wide_add = StableTuner(add_keys_kernel)
wide_add.keys = ["A", "B", "C"]
wide_add.strategy = [align32] * 3

exact_add = StableTuner(add_keys_kernel, StableTuner._strategy_table["default"])
exact_add.keys = ["A"]


def wide_wrapper(x, a, b, c):
    y = torch.empty_like(x)
    wide_add[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, a.numel(), b.numel(), c.numel(), x.numel()
    )
    return y


def exact_add_wrapper(x, a):
    y = torch.empty_like(x)
    exact_add[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, a.numel(), 96, 128, x.numel()
    )
    return y


@triton.jit(do_not_specialize_on_alignment=["X"])
def unguarded_copy_kernel(X, Y, N, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + offsets, tl.load(X + offsets, offsets < N, 0), offsets < N)


unguarded_copy = StableTuner(unguarded_copy_kernel, align32)


def unguarded_copy_wrapper(x):
    y = torch.empty_like(x)
    unguarded_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, x.numel()
    )
    return y


def three_body_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    three_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


def three_increment_wrapper(x):
    three_increment[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](x, x.numel())
    return x


def dynamic_increment_wrapper(x):
    dynamic_increment[lambda meta: (triton.cdiv(meta["N"], 16),)](x, x.numel())
    return x


def gems_copy_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    real_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


def flattened_linear(a, b):
    batch, seq, k = a.shape
    m = batch * seq
    n = b.shape[1]
    out = torch.empty((batch, seq, n), dtype=a.dtype, device=a.device)
    marker = torch.empty((), dtype=torch.int32, device=a.device)
    real_linear[
        lambda meta: (
            triton.cdiv(meta["M"], meta["BM"]),
            triton.cdiv(meta["N"], meta["BN"]),
        )
    ](a, b, out, marker, m, n, k)
    return out


@triton.jit
def bmm_route_kernel(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_bk,
    stride_ab,
    stride_ak,
    stride_bb,
    stride_bn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    batch = tl.program_id(2)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + ks
        a = tl.load(
            A + batch * stride_ab + rows[:, None] * stride_am + k[None, :] * stride_ak,
            (rows[:, None] < M) & (k[None, :] < K),
            0,
        )
        b = tl.load(
            B + batch * stride_bb + k[:, None] * stride_bk + cols[None, :] * stride_bn,
            (k[:, None] < K) & (cols[None, :] < N),
            0,
        )
        acc += tl.dot(a, b)
    tl.store(
        C + batch * M * N + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


def gems_bmm_wrapper(a, b):
    batch, m, k = a.shape
    n = b.shape[2]
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    real_bmm[
        lambda meta: (
            triton.cdiv(meta["M"], meta["BM"]),
            triton.cdiv(meta["N"], meta["BN"]),
            batch,
        )
    ](
        a,
        b,
        out,
        m,
        n,
        k,
        a.stride(1),
        b.stride(1),
        a.stride(0),
        a.stride(2),
        b.stride(0),
        b.stride(2),
    )
    return out


class FunctionMapIdentityTest(unittest.TestCase):
    def test_equal_binary_requires_equal_grid_and_argument_binding(self):
        spec = KernelLaunchSpec(
            specializations=(("variable", (("kind", "i32"),)),) * 2,
            cubin=b"identical cubin bytes",
            arch=80,
            kernel_name="kernel",
            signature=(),
            constexprs=(),
            grid=(("operand", 0), ("const", 1), ("const", 1)),
            block=(32, 1, 1),
            shared=0,
        )
        site = SimpleNamespace(
            device=0,
            arg_schema=ArgSchema((0, 1), ("M", "N"), ("i32", "i32"), ()),
        )
        key = spec.body_key(site)
        changed_grid = replace(spec, grid=(("operand", 1), *spec.grid[1:]))
        self.assertEqual(spec.cubin, changed_grid.cubin)
        self.assertNotEqual(key, changed_grid.body_key(site))
        rebound = SimpleNamespace(
            device=0,
            arg_schema=replace(site.arg_schema, dispatch_indices=(1, 0)),
        )
        self.assertNotEqual(key, spec.body_key(rebound))

    def test_kernel_record_has_no_host_or_site_back_reference(self):
        self.assertEqual(
            {field.name for field in fields(KernelRecord)},
            {
                "spec",
                "payload",
                "layout",
                "kernel_entry",
            },
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for real launches")
class FunctionMapLaunchTest(unittest.TestCase):
    def check_copy(self, compiled, n, block=512, dtype=torch.float32):
        x = torch.arange(n, device="cuda", dtype=dtype)
        y, marker = compiled(x)
        torch.testing.assert_close(y, x)
        if n:
            self.assertEqual(marker.item(), block)
        return x, y

    def routed_site(self, compiled, index=0):
        site = compiled._dispatch_sites[index]
        self.assertIsNotNone(site.function_route_spec)
        self.assertIsNotNone(site.active_function_version)
        self.assertEqual(site.active_function_version.schema, site.arg_schema)
        return site

    def test_unsigned_config_direct_and_indexed(self):
        compiled = trident.jit(config_wrapper)
        for n, value, misses in (
            (48, 200, 0),
            (48, 200, 0),
            (2048, 201, 1),
            (2048, 201, 1),
        ):
            x = torch.empty(n, device="cuda", dtype=torch.int32)
            self.assertEqual(compiled(x)[0].item(), n + value)
            self.assertEqual(self.routed_site(compiled).fallback_call_count, misses)

        version = self.routed_site(compiled).active_function_version
        self.assertEqual(
            {
                version.site.layout_catalog.resolve(record.layout)[0]
                for record in version.routes.values()
            },
            {0, -1},
        )

    def test_host_ir_and_callable_exports(self):
        import trident.backend as backend

        captured = []
        original = backend.ExecutionEngine

        def engine(module, **kwargs):
            captured.append(str(module))
            return original(module, **kwargs)

        compiled = trident.jit(three_body_wrapper)
        with patch.object(backend, "ExecutionEngine", side_effect=engine):
            self.check_copy(compiled, 1266)
            self.check_copy(compiled, 1248)
            self.check_copy(compiled, 2048, block=256)
        site = self.routed_site(compiled)
        source = str(compiled._sub_modules[0])
        self.assertIn("function_route", source)
        self.assertNotIn("gpu.binary", source)
        self.assertIn("dynamic_kernel_launch", source)
        self.assertIn("dynamic_indexed_kernel_launch", source)
        self.assertNotIn("dtype_code", source)
        self.assertNotIn("constant_specialization", source)
        [host] = captured
        for symbol in (
            "trident_route_lookup_v3",
            "trident_route_release_v3",
            "trident_route_install_v3",
            "mgpuLaunchKernel",
            "mgpuModuleLoad",
            "mgpuModuleGetFunction",
            "mgpuModuleUnload",
        ):
            self.assertIn(f"@{symbol}", host)
        # Private main_i is called only from the successful SCM leaf. The
        # packed inliner and symbol DCE remove the stand-alone function.
        self.assertIn("private @main_0", source)
        self.assertNotIn("__tvm_ffi_main_0", host)
        self.assertNotIn("__tvm_ffi_launcher_", host)
        self.assertIn("__tvm_ffi_install_", host)
        for forbidden in (
            "gpu.binary",
            "gpu.launch_func",
            "__trident_get_routes",
            "__assert_fail",
        ):
            self.assertNotIn(forbidden, host)
        version = site.active_function_version
        for symbol in (
            "__trident_load_kernel",
            site.function_route_spec.install_symbol,
            site.function_route_spec.clear_symbol,
        ):
            self.assertTrue(version.engine.raw_lookup(f"__tvm_ffi_{symbol}"))
        self.assertIsNone(version.clearer())
        for key, record in version.routes.items():
            self.assertIsNone(version.installer(*key, record.payload))
        self.check_copy(compiled, 1266)

    def test_loader_errors_leave_routes_intact(self):
        compiled = trident.jit(three_body_wrapper)
        self.check_copy(compiled, 1266)
        site = self.routed_site(compiled)
        version = site.active_function_version
        resources = dict(version.resources)
        routes = dict(version.routes)
        stats = runtime.get_global_func("trident.runtime.kernel_resource_stats")
        for change, message, loaded in (
            (dict(cubin=b"invalid CUDA image\0"), "mgpuModuleLoad", 0),
            (dict(kernel_name="missing_kernel"), "mgpuModuleGetFunction", 1),
        ):
            before = stats()
            with self.assertRaisesRegex(RuntimeError, message):
                install_observation(version, (-1,), replace(site.seed_spec, **change))
            after = stats()
            for key in ("modules_loaded", "modules_unloaded"):
                self.assertEqual(after[key] - before[key], loaded)
            self.assertEqual(version.resources, resources)
            self.assertEqual(version.routes, routes)
        self.check_copy(compiled, 1266)

    def test_dynamic_shared_memory(self):
        compiled = trident.jit(reduce_wrapper)
        x = torch.arange(1000, device="cuda", dtype=torch.float32)
        for _ in range(2):
            torch.testing.assert_close(compiled(x), x.sum().reshape(1))
        site = self.routed_site(compiled)
        self.assertGreater(site.seed_spec.shared, 0)
        self.assertEqual(site.fallback_call_count, 0)

    def test_cluster_launch(self):
        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("Triton cluster launches require SM90+")
        compiled = trident.jit(cluster_wrapper)
        x = torch.zeros(1024, device="cuda")
        for count in (1, 2):
            torch.testing.assert_close(compiled(x), torch.full_like(x, count))
        site = self.routed_site(compiled)
        self.assertEqual(site.seed_spec.num_ctas, 2)
        self.assertEqual(site.fallback_call_count, 0)

    def test_kernel_resources_unload_after_graph_collection(self):
        stats = runtime.get_global_func("trident.runtime.kernel_resource_stats")
        gc.collect()
        before = stats()
        compiled = trident.jit(three_body_wrapper)
        for n in (1266, 1248, 1264, 2048):
            self.check_copy(compiled, n, block=256 if n == 2048 else 512)
        torch.cuda.synchronize()
        loads = stats()["modules_loaded"] - before["modules_loaded"]
        self.assertEqual(
            loads, len(self.routed_site(compiled).active_function_version.resources)
        )
        self.assertGreater(loads, 0)
        del compiled
        gc.collect()
        self.assertEqual(
            stats()["modules_unloaded"] - before["modules_unloaded"], loads
        )

    def test_dynamic_grid_exact_write_range_and_alias(self):
        compiled = trident.jit(dynamic_increment_wrapper)
        for n, fallbacks in ((48, 0), (64, 0), (49, 1), (50, 1)):
            with self.subTest(n=n):
                storage = torch.arange(n + 16, device="cuda", dtype=torch.float32)
                x = storage[:n]
                y = compiled(x)
                expected = torch.arange(n + 16, device="cuda", dtype=torch.float32)
                expected[:n] += 1
                torch.testing.assert_close(storage, expected)
                self.assertEqual(y.data_ptr(), x.data_ptr())
                self.assertEqual(x.data_ptr(), storage.data_ptr())
                site = self.routed_site(compiled)
                self.assertEqual(site.fallback_call_count, fallbacks)
                route = site.function_route_spec
                self.assertEqual(
                    compute_route_key(route, (x, 48)), compute_route_key(route, (x, 64))
                )
                self.assertEqual(
                    compute_route_key(route, (x, 49)), compute_route_key(route, (x, 50))
                )
                self.assertNotEqual(
                    compute_route_key(route, (x, 48)), compute_route_key(route, (x, 49))
                )
                self.assertEqual(compiled._host_jit_count, 1)
                self.assertEqual(
                    len(site.active_function_version.routes), fallbacks + 1
                )
        # Each candidate's symbolic ceildiv reuses the FX-lowered grid operand.
        spec = site.seed_spec
        self.assertEqual(spec.grid[0][0], "operand")
        self.assertGreaterEqual(spec.grid[0][1], len(site.names))

    def test_old_body_new_key_then_new_body_preserves_all_routes(self):
        from trident.core.execution_engine import ExecutionEngine

        creations = []
        initialize = ExecutionEngine.__init__

        def track(engine, *args, **kwargs):
            creations.append(type(engine))
            initialize(engine, *args, **kwargs)

        rows = (
            (1266, 1, 1, 0),
            (1248, 2, 2, 1),
            (1264, 3, 2, 2),
            (1264, 3, 2, 2),
            (2048, 4, 3, 3),
            (2048, 4, 3, 3),
        )
        with patch.object(ExecutionEngine, "__init__", track):
            compiled = trident.jit(three_body_wrapper)
            previous = {}
            for n, routes, bodies, misses in rows:
                x, y = self.check_copy(compiled, n, block=256 if n == 2048 else 512)
                self.assertNotEqual(x.data_ptr(), y.data_ptr())
                site = self.routed_site(compiled)
                if not previous:
                    module = compiled._sub_modules[0]
                    executor = compiled.executor
                    version = site.active_function_version
                self.assertIs(compiled._sub_modules[0], module)
                self.assertIs(compiled.executor, executor)
                self.assertIs(site.active_function_version, version)
                self.assertEqual(len(version.routes), routes)
                self.assertEqual(len(version.bodies), bodies)
                self.assertEqual(site.fallback_call_count, misses)
                self.assertEqual(compiled._host_jit_count, 1)
                self.assertEqual(len(creations), 1)
                for key, record in previous.items():
                    self.assertIs(version.routes[key], record)
                previous = dict(version.routes)
            f32 = ((2 | (32 << 8) | (1 << 16)) << 1) | 1
            i32 = ((0 | (32 << 8) | (1 << 16)) << 1) | 1
            self.assertIs(
                version.routes[(91, f32, f32, i32)],
                version.routes[(89, f32, f32, i32)],
            )
            self.assertNotEqual(
                version.routes[(90, f32, f32, i32)].spec.cubin,
                version.routes[(89, f32, f32, i32)].spec.cubin,
            )
            for n in (1266, 1248, 1264, 2048):
                self.check_copy(compiled, n, block=256 if n == 2048 else 512)
            self.assertEqual(site.fallback_call_count, 3)
            self.assertEqual(len(creations), 1)

    def test_wide_three_align32_and_four_fields_exceed_63bit_budget(self):
        compiled = trident.jit(wide_wrapper)
        x = torch.arange(48, device="cuda", dtype=torch.int32)
        b, c = size_holder(96), size_holder(128)
        for a, misses in ((64, 0), (33_554_241, 1), (33_554_241, 1)):
            y = compiled(x, size_holder(a), b, c)
            torch.testing.assert_close(y, x + a + 96 + 128, rtol=0, atol=0)
            site = self.routed_site(compiled)
            self.assertEqual(site.fallback_call_count, misses)
            self.assertEqual(len(site.active_function_version.routes), 1 + misses)
        fields_by_name = {
            site.names[f.operand_index]: f for f in site.function_route_spec.fields
        }
        for name in ("A", "B", "C"):
            self.assertEqual(
                (fields_by_name[name].bucket, fields_by_name[name].divisibility),
                ("align32", 16),
            )
        self.assertEqual(fields_by_name["N"].bucket, "none")
        self.assertEqual(
            fields_by_name["X"],
            TensorClassification(
                site.names.index("X"), include_dtype=True, divisibility=16
            ),
        )
        self.assertEqual(compiled._host_capture_count, 1)
        self.assertEqual(compiled._host_jit_count, 1)

    def test_dynamic_exact_learns_and_reuses_body(self):
        compiled = trident.jit(exact_add_wrapper)
        x = torch.arange(48, device="cuda", dtype=torch.int32)
        for a, misses in ((16, 0), (32, 1), (16, 1), (32, 1)):
            y = compiled(x, size_holder(a))
            torch.testing.assert_close(y, x + a + 96 + 128, rtol=0, atol=0)
            site = self.routed_site(compiled)
            self.assertEqual(site.fallback_call_count, misses)
            version = site.active_function_version
            self.assertEqual(len(version.routes), 1 + misses)
            self.assertEqual(len(version.bodies), 1)
        self.assertIn(
            ("A", "exact"),
            [
                (site.names[f.operand_index], f.bucket)
                for f in site.function_route_spec.fields
                if isinstance(f, IntegerClassification)
            ],
        )
        self.assertEqual(compiled._host_jit_count, 1)

    def test_pointer_alignment_allocations_and_opt_out(self):
        a1 = torch.arange(48, device="cuda", dtype=torch.float32)
        a2 = a1 + 100
        base = torch.arange(49, device="cuda", dtype=torch.float32)
        unaligned = base[1:]
        self.assertNotEqual(a1.data_ptr(), a2.data_ptr())
        self.assertEqual(a1.data_ptr() % 16, 0)
        self.assertEqual(a2.data_ptr() % 16, 0)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)

        compiled = trident.jit(stable_wrapper)
        for x, misses in ((a1, 0), (a2, 0), (unaligned, 1), (unaligned, 1), (a1, 1)):
            y, marker = compiled(x)
            torch.testing.assert_close(y, x, rtol=0, atol=0)
            self.assertEqual(marker.item(), 512)
            site = self.routed_site(compiled)
            self.assertEqual(site.fallback_call_count, misses)
            self.assertEqual(len(site.active_function_version.routes), 1 + misses)
        self.assertEqual(compiled._host_jit_count, 1)

        opted_out = trident.jit(unguarded_copy_wrapper)
        for x in (a1, unaligned):
            torch.testing.assert_close(opted_out(x), x, rtol=0, atol=0)
            site = self.routed_site(opted_out)
            self.assertEqual(site.fallback_call_count, 0)
            self.assertEqual(len(site.active_function_version.routes), 1)
        self.assertNotIn(
            site.names.index("X"),
            [
                f.operand_index
                for f in site.function_route_spec.fields
                if isinstance(f, TensorClassification) and f.divisibility == 16
            ],
        )
        self.assertEqual(opted_out._host_jit_count, 1)

    def test_one_guard_tuple_per_capture(self):
        import trident.backend as backend

        compiled = trident.jit(stable_wrapper)
        captured = []
        parse = backend.parse_guards

        def record(gs):
            codes = parse(gs)
            captured.append(codes)
            return codes

        with (
            patch.object(backend, "parse_guards", side_effect=record),
            patch.object(
                compiled._dispatcher, "add", wraps=compiled._dispatcher.add
            ) as add,
        ):
            for dtype in (torch.float32, torch.float16, torch.float32):
                self.check_copy(compiled, 64, dtype=dtype)
        self.assertEqual(len(captured), 2)
        self.assertEqual(compiled._dispatcher.symbols(), ["main_0", "main_1"])
        for codes, added in zip(captured, add.call_args_list, strict=True):
            self.assertIs(codes, added.args[0])

    def test_copy_unknown_intermediate(self):
        def intermediate(x):
            return stable_wrapper(x + x)

        compiled = trident.jit(intermediate)
        for n in (33, 48, 48):
            x = torch.arange(n, device="cuda", dtype=torch.float32)
            y, _ = compiled(x)
            torch.testing.assert_close(y, x + x)
        site = self.routed_site(compiled)
        integer, *tensors = site.function_route_spec.fields
        self.assertEqual((integer.operand_index, integer.bucket), (3, "align32"))
        self.assertEqual(
            tensors,
            [
                TensorClassification(i, include_dtype=True, divisibility=16)
                for i in range(3)
            ],
        )
        self.assertEqual(site.fallback_call_count, 1)
        self.assertEqual(compiled._host_jit_count, 1)

    def test_offset_learns_once_and_dtype_creates_host(self):
        compiled = trident.jit(stable_wrapper)
        self.check_copy(compiled, 48)
        site = self.routed_site(compiled)
        version = site.active_function_version
        self.assertEqual(site.fallback_call_count, 0)
        self.assertEqual(len(version.routes), 1)
        x = torch.arange(49, device="cuda", dtype=torch.float32)[1:]
        self.assertNotEqual(x.data_ptr() % 16, 0)
        for _ in range(2):
            y, marker = compiled(x)
            torch.testing.assert_close(y, x)
            self.assertEqual(marker.item(), 512)
            self.assertEqual(site.fallback_call_count, 1)
            self.assertEqual(len(version.routes), 2)
            gm = getattr(compiled, "_trident_kernel", compiled)
            self.assertIsNone(gm._pending_dispatch_update)
        self.check_copy(compiled, 48)
        self.assertEqual(site.fallback_call_count, 1)
        self.assertIs(site.active_function_version, version)
        self.assertEqual(compiled._host_jit_count, 1)
        f32 = (2 | (32 << 8) | (1 << 16)) << 1
        i32 = ((0 | (32 << 8) | (1 << 16)) << 1) | 1
        self.assertEqual(
            set(version.routes),
            {(15, f32 | 1, f32 | 1, i32), (15, f32, f32 | 1, i32)},
        )
        integer, *tensors = site.function_route_spec.fields
        self.assertEqual((integer.operand_index, integer.bucket), (3, "align32"))
        self.assertEqual(
            tensors,
            [
                TensorClassification(i, include_dtype=True, divisibility=16)
                for i in range(3)
            ],
        )
        self.assertFalse(site.function_route_spec.fields[0].lower_proven)
        self.assertEqual(dict(site.seed_spec.signature)["X"], "*fp32")
        before = dict(version.routes)
        self.check_copy(compiled, 48, dtype=torch.float16)
        self.assertEqual(len(compiled._sub_modules), 2)
        self.assertIn("main_1", str(compiled._sub_modules[1]))
        self.assertEqual(site.active_function_version.routes, before)
        self.assertEqual(
            dict(compiled._dispatch_sites[-1].seed_spec.signature)["X"], "*fp16"
        )

    def test_joint_classes_do_not_form_cartesian_product(self):
        compiled = trident.jit(stable_wrapper)
        for n, fallbacks in ((48, 0), (65, 1), (49, 2), (49, 2)):
            self.check_copy(compiled, n)
            site = self.routed_site(compiled)
            self.assertEqual(site.fallback_call_count, fallbacks)
        self.assertEqual(len(site.active_function_version.routes), 3)

    def test_unsupported_capture_preserves_native_routes(self):
        from trident.triton_dispatch import resolve_kernel_spec

        compiled = trident.jit(stable_wrapper)
        self.check_copy(compiled, 48)
        site = self.routed_site(compiled)
        version = site.active_function_version
        routes = dict(version.routes)
        self.assertTrue(routes)

        def unsupported_spec(*args):
            return replace(resolve_kernel_spec(*args), requires_scratch=True)

        gm = getattr(compiled, "_trident_kernel", compiled)
        with (
            patch(
                "trident.triton_dispatch.resolve_kernel_spec",
                side_effect=unsupported_spec,
            ),
            patch.object(
                gm,
                "_commit_function_route_update",
                wraps=gm._commit_function_route_update,
            ) as commit,
        ):
            self.check_copy(compiled, 65)
        commit.assert_not_called()
        self.assertFalse(version.disabled)
        self.assertEqual(version.routes, routes)
        self.assertEqual(site.fallback_call_count, 1)
        self.check_copy(compiled, 48)
        self.assertEqual(site.fallback_call_count, 1)

    def test_first_miss_hit_and_failed_install_execute_once(self):
        compiled = trident.jit(three_increment_wrapper)
        for n in (1266, 1248, 1264, 1264, 1266):
            x = torch.zeros(n, device="cuda")
            result = compiled(x)
            self.assertEqual(result.data_ptr(), x.data_ptr())
            torch.testing.assert_close(x, torch.ones_like(x))
        site = self.routed_site(compiled)
        routes = dict(site.active_function_version.routes)
        for target in ("prepare_record", "installer"):
            with self.subTest(target=target):
                context = (
                    patch(
                        "trident.backend.prepare_record",
                        side_effect=RuntimeError("injected preparation failure"),
                    )
                    if target == "prepare_record"
                    else patch.object(
                        site.active_function_version,
                        "installer",
                        side_effect=RuntimeError("injected install failure"),
                    )
                )
                x = torch.zeros(2048, device="cuda")
                with context, self.assertWarnsRegex(RuntimeWarning, "injected"):
                    result = compiled(x)
                self.assertEqual(result.data_ptr(), x.data_ptr())
                torch.testing.assert_close(x, torch.ones_like(x))
                self.assertEqual(site.active_function_version.routes, routes)
                self.assertIsNone(compiled._pending_dispatch_update)
        x = torch.zeros(2048, device="cuda")
        compiled(x)
        compiled(x)
        torch.testing.assert_close(x, torch.full_like(x, 2))

    def test_callback_failure_does_not_launch_or_retry(self):
        compiled = trident.jit(routed_increment_wrapper)
        compiled(torch.zeros(48, device="cuda"))
        site = self.routed_site(compiled)
        original = site.source_tuner

        class FailingTuner:
            def __getattr__(self, name):
                return getattr(original, name)

            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    raise RuntimeError("callback refused launch")

                return launch

        value = torch.zeros(49, device="cuda")
        with patch.object(site, "source_tuner", FailingTuner()):
            with self.assertRaisesRegex(RuntimeError, "callback refused launch"):
                compiled(value)
        torch.testing.assert_close(value, torch.zeros_like(value))
        self.assertEqual(site.fallback_call_count, 1)
        self.assertIsNone(compiled._pending_dispatch_update)

    def test_two_graphs_same_site_are_isolated(self):
        first = trident.jit(stable_wrapper)
        second = trident.jit(stable_wrapper)
        import trident.triton_dispatch as dispatch

        build = dispatch.build_function_route_spec

        def same_name(*args, **kwargs):
            info = build(*args, **kwargs)
            if info is None:
                return None
            route, key = info
            return replace(route, site="shared_site"), key

        with patch.object(dispatch, "build_function_route_spec", side_effect=same_name):
            for compiled in (first, second):
                self.check_copy(compiled, 48)
        left, right = self.routed_site(first), self.routed_site(second)
        self.assertEqual(left.function_route_spec.site, right.function_route_spec.site)
        self.assertIsNot(
            left.active_function_version.engine, right.active_function_version.engine
        )
        self.check_copy(first, 49)
        self.assertEqual(len(left.active_function_version.routes), 2)
        self.assertEqual(len(right.active_function_version.routes), 1)
        self.check_copy(second, 49)
        self.assertEqual(right.fallback_call_count, 1)

    def test_growth_dtype_and_full_rebuild_replay_data_only_routes(self):
        compiled = trident.jit(stable_wrapper)
        sizes = [1266, 1248, 1264, *range(2081, 2081 + 32 * 24, 32)]
        for n in sizes:
            self.check_copy(compiled, n)
        site = self.routed_site(compiled)
        old = site.active_function_version
        routes = dict(old.routes)
        self.assertGreaterEqual(len(routes), 20)
        f32 = ((2 | (32 << 8) | (1 << 16)) << 1) | 1
        i32 = ((0 | (32 << 8) | (1 << 16)) << 1) | 1
        self.assertIs(routes[(91, f32, f32, i32)], routes[(89, f32, f32, i32)])
        self.check_copy(compiled, 48, dtype=torch.float16)
        self.assertEqual(len(compiled._sub_modules), 2)
        self.assertEqual(site.active_function_version.routes, routes)
        before = site.fallback_call_count
        loads = compiled._kernel_load_count
        compiled.executor = compiled.stub_compile()
        self.assertEqual(compiled._kernel_load_count, loads)
        new = site.active_function_version
        self.assertIsNot(new.loader, old.loader)
        self.assertIsNot(new, old)
        self.assertIsNot(new.engine, old.engine)
        self.assertIsNot(new.installer, old.installer)
        self.assertEqual(new.routes, routes)
        for words, record in routes.items():
            self.assertIs(new.routes[words], record)
        # Clearing the old holder must not clear the newly replayed holder.
        self.assertIsNone(old.clearer())
        for n in sizes:
            self.check_copy(compiled, n)
        self.assertEqual(site.fallback_call_count, before)
        old_ref = weakref.ref(old)
        del old
        gc.collect()
        self.assertIsNone(old_ref())

    def test_current_nondefault_stream_not_capture_stream(self):
        compiled = trident.jit(three_increment_wrapper)
        first, second = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(first):
            x = torch.zeros(48, device="cuda")
            compiled(x)
        first.synchronize()
        with torch.cuda.stream(second):
            x.fill_(5)
            result = compiled(x)
            result.mul_(2)
        second.synchronize()
        torch.testing.assert_close(x, torch.full_like(x, 12))
        self.routed_site(compiled)


@unittest.skipUnless(
    torch.cuda.is_available(), "real FlagGems and Triton binder require CUDA"
)
class RealFlagGemsFunctionMapTest(unittest.TestCase):
    """Real dependency checks, explicitly separate from deterministic tuner tests."""

    check_copy = FunctionMapLaunchTest.check_copy
    routed_site = FunctionMapLaunchTest.routed_site

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, "/workspace/FlagGems/src")
        try:
            from flag_gems.utils.libentry import libtuner
        except ImportError as exc:
            raise unittest.SkipTest(f"real FlagGems unavailable: {exc}") from exc
        global real_copy, real_linear, real_bmm
        real_copy = libtuner(
            configs=[triton.Config({"BLOCK": 512})], key=["N"], strategy="align32"
        )(copy_kernel.fn)
        real_linear = libtuner(
            configs=[triton.Config({"BM": 16, "BN": 32, "BK": 32})],
            key=["M", "N", "K"],
            strategy="align32",
        )(matmul_kernel.fn)

        real_bmm = libtuner(
            configs=[triton.Config({"BM": 16, "BN": 32, "BK": 32})],
            key=["M", "N", "K", "stride_am", "stride_bk"],
            strategy=["log", "log", "log", "align32", "align32"],
        )(bmm_route_kernel)

    def test_real_multikey_bmm_kv_cache_growth_and_replay(self):
        compiled = trident.jit(gems_bmm_wrapper)
        sizes = (80, 96, 128, 129, 160, 200)
        inputs = [
            (
                torch.randn(2, 1, k, device="cuda", dtype=torch.float16),
                torch.randn(2, k, 64, device="cuda", dtype=torch.float16),
            )
            for k in sizes
        ]
        for a, b in inputs:
            torch.testing.assert_close(
                compiled(a, b), torch.bmm(a, b), atol=0.03, rtol=0.01
            )
            site = self.routed_site(compiled)
            fields = site.function_route_spec.fields
            self.assertEqual(
                [site.names[f.operand_index] for f in fields],
                [
                    "N",
                    "K",
                    "stride_am",
                    "stride_bk",
                    "stride_ab",
                    "stride_bb",
                    "A",
                    "B",
                    "C",
                ],
            )
            self.assertEqual(
                [f.bucket for f in fields[:6]],
                ["log"] * 2 + ["align32"] * 2 + ["none"] * 2,
            )
            self.assertEqual(
                fields[6:],
                tuple(
                    TensorClassification(
                        site.names.index(name), include_dtype=True, divisibility=16
                    )
                    for name in ("A", "B", "C")
                ),
            )
            self.assertEqual(
                [(f.specialize_one, f.divisibility) for f in fields[4:6]],
                [(True, 16)] * 2,
            )
            self.assertFalse(
                any(
                    f.lower_proven or f.upper_proven
                    for f in fields
                    if isinstance(f, IntegerClassification)
                )
            )
            f16 = ((2 | (16 << 8) | (1 << 16)) << 1) | 1
            self.assertEqual(site.seed_key, (15, 17, 17, 15, 2, 2, f16, f16, f16))
            self.assertEqual(compiled._host_jit_count, 1)
        fallbacks = site.fallback_call_count
        self.assertGreater(fallbacks, 0)
        for a, b in inputs:
            torch.testing.assert_close(
                compiled(a, b), torch.bmm(a, b), atol=0.03, rtol=0.01
            )
        self.assertEqual(site.fallback_call_count, fallbacks)
        self.assertEqual(compiled._host_jit_count, 1)

    def test_matrix_offset_learns_and_replays(self):
        for wrapper, shape, reference in (
            (flattened_linear, (3, 16, 32), torch.matmul),
            (gems_bmm_wrapper, (2, 1, 80), torch.bmm),
        ):
            compiled = trident.jit(wrapper)
            base = torch.randn(
                (*shape[:-1], shape[-1] + 1), device="cuda", dtype=torch.float16
            ).flatten()
            bshape = (32, 32) if wrapper is flattened_linear else (2, 80, 64)
            b = torch.randn(bshape, device="cuda", dtype=torch.float16)
            for offset in (0, 1, 1):
                a = base.narrow(0, offset, shape[0] * shape[1] * shape[2]).view(shape)
                result = compiled(a, b)
                torch.testing.assert_close(
                    result, reference(a, b), atol=0.03, rtol=0.01
                )
                self.assertFalse(torch._C._is_alias_of(result, a))
                self.assertFalse(torch._C._is_alias_of(result, b))
            self.assertEqual(compiled._host_jit_count, 1)
            self.assertEqual(self.routed_site(compiled).fallback_call_count, 1)

    def test_real_config_cache_and_binder_joint_boundaries(self):
        compiled = trident.jit(gems_copy_wrapper)
        self.check_copy(compiled, 4)
        site = self.routed_site(compiled)
        self.assertEqual(type(real_copy.cache).__name__, "ConfigCache")
        device = triton.runtime.driver.active.get_current_device()
        binder = real_copy.fn.device_caches[device][-1]
        x = torch.empty(80, device="cuda")
        y = torch.empty_like(x)
        marker = torch.empty((), device="cuda", dtype=torch.int32)
        values = (0, 1, 2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65)
        classifications = {}
        for n in (*values, -1, 2**31):
            args = dict(X=x, Y=y, Marker=marker, N=n)
            _, specialization, _ = binder(
                **args,
                **real_copy.configs[0].all_kwargs(),
                debug=real_copy.fn.debug or triton.knobs.runtime.debug,
                instrumentation_mode=triton.knobs.compilation.instrumentation_mode,
            )
            key = compute_route_key(site.function_route_spec, (x, y, marker, n))
            if n not in values:
                self.assertIsNone(key)
                continue
            classifications[n] = (real_copy.get_key(args), specialization)
        for a in values:
            for b in values:
                self.assertEqual(
                    compute_route_key(site.function_route_spec, (x, y, marker, a))
                    == compute_route_key(site.function_route_spec, (x, y, marker, b)),
                    classifications[a] == classifications[b],
                    (a, b),
                )
        for n in values:
            self.check_copy(compiled, n)
        before = sum(s.fallback_call_count for s in compiled._dispatch_sites)
        for n in values:
            self.check_copy(compiled, n)
        self.assertEqual(
            sum(s.fallback_call_count for s in compiled._dispatch_sites), before
        )

    def test_real_libtuner_flattened_linear(self):
        compiled = trident.jit(flattened_linear)
        b = torch.randn(32, 32, device="cuda", dtype=torch.float16)
        for batch, seq in ((3, 16), (4, 16), (7, 7), (5, 10)):
            a = torch.randn(batch, seq, 32, device="cuda", dtype=torch.float16)
            out = compiled(a, b)
            torch.testing.assert_close(out, a @ b, atol=0.03, rtol=0.01)
            site = self.routed_site(compiled)
            fields = site.function_route_spec.fields
            self.assertEqual(
                [site.names[f.operand_index] for f in fields],
                ["M", "N", "K", "A", "B", "C", "Marker"],
            )
            self.assertEqual([f.bucket for f in fields[:3]], ["align32"] * 3)
            self.assertEqual(
                fields[3:],
                tuple(
                    TensorClassification(
                        site.names.index(name), include_dtype=True, divisibility=16
                    )
                    for name in ("A", "B", "C", "Marker")
                ),
            )
            self.assertFalse(
                any(
                    f.lower_proven or f.upper_proven
                    for f in fields
                    if isinstance(f, IntegerClassification)
                )
            )
            f16 = ((2 | (16 << 8) | (1 << 16)) << 1) | 1
            i32 = ((0 | (32 << 8) | (1 << 16)) << 1) | 1
            self.assertEqual(site.seed_key, (15, 13, 13, f16, f16, f16, i32))
            self.assertIn(
                compute_route_key(
                    site.function_route_spec,
                    (
                        a,
                        b,
                        out,
                        torch.empty((), dtype=torch.int32, device=a.device),
                        batch * seq,
                        32,
                        32,
                    ),
                ),
                site.active_function_version.routes,
            )
        self.assertEqual(compiled._host_capture_count, 1)
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertEqual(site.fallback_call_count, 1)


if __name__ == "__main__":
    unittest.main()
