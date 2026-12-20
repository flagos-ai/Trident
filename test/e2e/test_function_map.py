# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Section 5 acceptance tests for the default module-global Function Map.

CUDA tests exercise the real Host and standalone Launchers. CPU native packed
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
from trident.triton_dispatch import (
    ArgSchema,
    LauncherRecord,
    PendingDispatchCase,
    canonical_body_key,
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


three_copy = ThreeBodyTuner(copy_kernel.fn)
three_increment = ThreeBodyTuner(increment_dynamic)
dynamic_increment = StableTuner(increment_dynamic, align32, block=16)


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
        spec = PendingDispatchCase(
            (),
            (("variable", (("kind", "i32"),)),) * 2,
            b"identical cubin bytes",
            80,
            "kernel",
            (),
            (),
            (("operand", 0), ("const", 1), ("const", 1)),
            (32, 1, 1),
            0,
        )
        site = SimpleNamespace(
            device=0,
            arg_schema=ArgSchema((0, 1), ("M", "N"), ("i32", "i32"), ()),
        )
        key = canonical_body_key(site, spec)
        changed_grid = replace(spec, grid=(("operand", 1), *spec.grid[1:]))
        self.assertEqual(spec.cubin, changed_grid.cubin)
        self.assertNotEqual(key, canonical_body_key(site, changed_grid))
        rebound = SimpleNamespace(
            device=0,
            arg_schema=replace(site.arg_schema, dispatch_indices=(1, 0)),
        )
        self.assertNotEqual(key, canonical_body_key(rebound, spec))

    def test_launcher_record_has_no_host_or_site_back_reference(self):
        self.assertEqual(
            {field.name for field in fields(LauncherRecord)},
            {"body_key", "cubin", "schema", "engine", "fn", "export_name"},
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
        self.assertEqual(site.cases, [])
        self.assertEqual(site.active_function_version.schema, site.arg_schema)
        return site

    @staticmethod
    def counts(compiled):
        return (
            compiled._host_jit_count,
            compiled._launcher_compile_count,
        )

    def test_host_and_each_launcher_ir_and_callable_exports(self):
        import trident.backend as backend
        import trident.triton_dispatch as dispatch

        captured = []
        original = dispatch.ExecutionEngine

        def engine(module, **kwargs):
            captured.append(str(module))
            return original(module, **kwargs)

        compiled = trident.jit(three_body_wrapper)
        with patch.object(dispatch, "ExecutionEngine", side_effect=engine):
            self.check_copy(compiled, 1266)
            self.check_copy(compiled, 1248)
            self.check_copy(compiled, 2048, block=256)
        site = self.routed_site(compiled)
        source = str(compiled._sub_modules[0])
        self.assertIn("function_route", source)
        self.assertIn("cases = []", source)
        self.assertNotIn("gpu.binary", source)
        self.assertNotIn("kernel_launch", source)
        host_modules = []
        host_engine = backend.ExecutionEngine

        def capture_host(module, **kwargs):
            host_modules.append(str(module))
            return host_engine(module, **kwargs)

        with patch.object(backend, "ExecutionEngine", side_effect=capture_host):
            compiled.executor = compiled.stub_compile()
        [host] = host_modules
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
            site.function_route_spec.install_symbol,
            site.function_route_spec.clear_symbol,
        ):
            self.assertTrue(version.engine.raw_lookup(f"__tvm_ffi_{symbol}"))
        self.assertIsNone(version.clearer())
        for key, record in version.routes.items():
            self.assertIsNone(version.installer(*key, record.fn))
        self.check_copy(compiled, 1266)
        self.assertEqual(len(captured), 3)
        records = list(version.bodies.values())
        for text, record in zip(captured, records, strict=True):
            self.assertIn(record.export_name, text)
            for other in records:
                if other is not record:
                    self.assertNotIn(other.export_name, text)
            for forbidden in (
                "main_0",
                "function_route",
                "triton_dispatch",
                site.fallback_name,
                "__tvm_ffi_install_",
                "__trident_get_routes",
            ):
                self.assertNotIn(forbidden, text)
            self.assertEqual(text.count("llvm.func @__tvm_ffi_launcher_"), 1)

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
        # The same symbolic ceildiv must be evaluated using each call's M.
        spec = site.seed_spec
        from trident.triton_dispatch import eval_grid_expr

        for n, expected in ((48, 3), (64, 4), (49, 4), (50, 4)):
            values = [None] * len(site.names)
            values[site.names.index("N")] = n
            values[site.names.index("BLOCK")] = 16
            self.assertEqual(eval_grid_expr(spec.grid[0], values), expected)

    def test_old_body_new_key_then_new_body_preserves_all_routes(self):
        compiled = trident.jit(three_body_wrapper)
        self.check_copy(compiled, 1266)
        self.check_copy(compiled, 1248)
        site = self.routed_site(compiled)
        version = site.active_function_version
        self.assertIn((90, 1, 1, 1), version.routes)
        self.assertIn((89, 1, 1, 1), version.routes)
        self.assertNotIn((91, 1, 1, 1), version.routes)
        self.assertNotEqual(
            version.routes[(90, 1, 1, 1)].cubin, version.routes[(89, 1, 1, 1)].cubin
        )
        before = self.counts(compiled)
        module = compiled._sub_modules[0]
        executor = compiled.executor
        self.assertEqual(len(version.bodies), 2)
        fallback = site.fallback_call_count
        with (
            patch(
                "trident.backend.compile_launcher",
                side_effect=AssertionError("unexpected launcher compile"),
            ) as launcher,
            patch(
                "trident.backend.ExecutionEngine",
                side_effect=AssertionError("unexpected Host engine"),
            ) as host,
            patch(
                "trident.triton_dispatch.ExecutionEngine",
                side_effect=AssertionError("unexpected launcher engine"),
            ) as engine,
            patch.object(
                compiled,
                "_compile_host_module",
                side_effect=AssertionError("unexpected Host compile"),
            ) as rebuild,
        ):
            for n, delta in ((1266, 0), (1264, 1), (1264, 1), (1266, 1)):
                self.check_copy(compiled, n)
                self.assertEqual(site.fallback_call_count, fallback + delta)
            for spy in (launcher, host, engine, rebuild):
                spy.assert_not_called()
        self.assertIs(version.routes[(91, 1, 1, 1)], version.routes[(89, 1, 1, 1)])
        self.assertEqual(self.counts(compiled), before)
        self.assertIs(compiled._sub_modules[0], module)
        self.assertIs(compiled.executor, executor)
        self.assertIs(site.active_function_version, version)
        self.assertEqual(len(version.routes), 3)
        old_routes = dict(version.routes)
        fallback = site.fallback_call_count
        for _ in range(2):
            self.check_copy(compiled, 2048, block=256)
        self.assertEqual(site.fallback_call_count, fallback + 1)
        self.assertEqual(self.counts(compiled), (before[0], before[1] + 1))
        self.assertEqual(len(version.bodies), 3)
        for key, record in old_routes.items():
            self.assertIs(version.routes[key], record)
        for n in (1266, 1248, 1264):
            self.check_copy(compiled, n)
        self.assertEqual(site.fallback_call_count, fallback + 1)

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
            site.names[f.operand_index]: (f.strategy, f.jit_mode)
            for f in site.function_route_spec.fields
        }
        for name in ("A", "B", "C"):
            self.assertEqual(fields_by_name[name], ("align32", "align16"))
        self.assertEqual(fields_by_name["N"][0], "jit_only")
        self.assertEqual(fields_by_name["X"][0], "ptr_align16")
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
                (site.names[f.operand_index], f.strategy)
                for f in site.function_route_spec.fields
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
                if f.strategy == "ptr_align16"
            ],
        )
        self.assertEqual(opted_out._host_jit_count, 1)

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
            self.assertIsNone(compiled._pending_dispatch_update)
        self.check_copy(compiled, 48)
        self.assertEqual(site.fallback_call_count, 1)
        self.assertIs(site.active_function_version, version)
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertEqual(set(version.routes), {(15, 1, 1, 1), (15, 0, 1, 1)})
        before = dict(version.routes)
        self.check_copy(compiled, 48, dtype=torch.float16)
        self.assertEqual(len(compiled._sub_modules), 2)
        self.assertIn("main_1", str(compiled._sub_modules[1]))
        self.assertEqual(site.active_function_version.routes, before)

    def test_joint_classes_do_not_form_cartesian_product(self):
        compiled = trident.jit(stable_wrapper)
        for n, fallbacks in ((48, 0), (65, 1), (49, 2), (49, 2)):
            self.check_copy(compiled, n)
            site = self.routed_site(compiled)
            self.assertEqual(site.fallback_call_count, fallbacks)
        self.assertEqual(len(site.active_function_version.routes), 3)

    def test_first_miss_hit_and_failed_install_execute_once(self):
        compiled = trident.jit(three_increment_wrapper)
        for n in (1266, 1248, 1264, 1264, 1266):
            x = torch.zeros(n, device="cuda")
            result = compiled(x)
            self.assertEqual(result.data_ptr(), x.data_ptr())
            torch.testing.assert_close(x, torch.ones_like(x))
        site = self.routed_site(compiled)
        routes = dict(site.active_function_version.routes)
        for target in ("compile_launcher", "installer"):
            with self.subTest(target=target):
                context = (
                    patch(
                        "trident.backend.compile_launcher",
                        side_effect=RuntimeError("injected compile failure"),
                    )
                    if target == "compile_launcher"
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
                def launch(**kwargs):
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
        self.assertIs(routes[(91, 1, 1, 1)], routes[(89, 1, 1, 1)])
        self.check_copy(compiled, 48, dtype=torch.float16)
        self.assertEqual(len(compiled._sub_modules), 2)
        self.assertEqual(site.active_function_version.routes, routes)
        before = site.fallback_call_count
        compiled.executor = compiled.stub_compile()
        new = site.active_function_version
        self.assertIsNot(new, old)
        self.assertIsNot(new.engine, old.engine)
        self.assertIsNot(new.installer, old.installer)
        self.assertEqual(new.routes, routes)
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
            self.assertGreater(len(site.function_route_spec.fields), 1)
            self.assertEqual(compiled._host_jit_count, 1)
        fallbacks = site.fallback_call_count
        self.assertGreater(fallbacks, 0)
        for a, b in inputs:
            torch.testing.assert_close(
                compiled(a, b), torch.bmm(a, b), atol=0.03, rtol=0.01
            )
        self.assertEqual(site.fallback_call_count, fallbacks)
        self.assertEqual(compiled._host_jit_count, 1)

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
        values = (0, 1, 2, 3, 4, 5, 8, 16, 17, 32, 33, 48, 64, 65)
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
            self.assertIn(
                "M",
                [
                    site.names[field.operand_index]
                    for field in site.function_route_spec.fields
                ],
            )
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
