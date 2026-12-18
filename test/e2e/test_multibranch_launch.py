# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Single-host native dispatch, cold-path execution, and transactional updates."""

import difflib
import unittest
from pathlib import Path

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


class MultibranchLaunchTest(unittest.TestCase):
    def test_pruned_copy_both_orders(self):
        snapshots = []
        for order in ((16, 4096, 16, 4096), (4096, 16, 4096, 16)):
            compiled = trident.jit(copy_wrapper)
            for index, n in enumerate(order):
                x = torch.arange(n, device="cuda", dtype=torch.float32)
                y, marker = compiled(x)
                torch.testing.assert_close(y, x)
                self.assertEqual(marker.item(), 16 if n <= 32 else 128)
                if index < 2:
                    source = str(compiled._sub_modules[0])
                    self.assertIn("tvm_ffi_api.triton_dispatch", source)
                    self.assertIn("@main_0", source)
                    self.assertNotIn("PlanTable", source)
                    self.assertNotIn("get_key", source)
                    self.assertEqual(len(compiled._dispatch_sites[0].cases), index + 1)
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
                        snapshots.append(
                            f"order={order}, call={index + 1}\n{source}\nLOWERED\n{lowered}"
                        )
            self.assertEqual(compiled._host_capture_count, 1)
            self.assertEqual(compiled._host_jit_count, 2)
            self.assertEqual(compiled._dispatch_sites[0].fallback_call_count, 1)
            self.assertEqual(len(compiled._sub_modules), 1)

        def readable_ir(text):
            lines = []
            for line in text.splitlines():
                if "gpu.binary @" in line:
                    line = line.split(" [", 1)[0] + " [<cubin bytes omitted>]"
                elif "llvm.mlir.global" in line and len(line) > 2000:
                    line = line[:150] + " <binary initializer omitted>"
                lines.append(line)
            return "\n".join(lines)

        readable = [readable_ir(text) for text in snapshots]
        diff = "\n".join(
            difflib.unified_diff(
                readable[0].splitlines(),
                readable[1].splitlines(),
                fromfile="first launch",
                tofile="second launch",
            )
        )
        Path("/tmp/trident_v2_ir_comparison.txt").write_text(
            "\n\n".join(readable) + "\n\nDIFF\n" + diff
        )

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
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertEqual(site.fallback_call_count, 1)


def align32(value):
    return (
        0
        if value == 0
        else 1 << (value - 1).bit_length()
        if value <= 32
        else (value + 31) // 32 * 32
    )


def log_bucket(value):
    return 1 << (value - 1).bit_length()


class StableTuner(triton.runtime.autotuner.Autotuner):
    """Deterministic registry-backed tuner with the native config/JIT caches."""

    _strategy_table = {
        "default": lambda value: value,
        "align32": align32,
        "log": log_bucket,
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
stable_copy_b16 = StableTuner(copy_kernel.fn, align32, block=16)
exact_copy = StableTuner(copy_kernel.fn)
log_copy = StableTuner(copy_kernel.fn, log_bucket)


def stable_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    stable_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


def stable_b16_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    stable_copy_b16[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


def log_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    log_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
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
    annotated_tiles_kernel[(1,)](x, y, x.numel() - 1, BLOCK=16)
    return y


class DispatchCacheTest(unittest.TestCase):
    def test_annotated_equal_to_one(self):
        compiled = trident.jit(annotated_tiles_wrapper)
        for n_tiles, fallback_count in ((1, 0), (1, 0), (2, 1), (3, 1), (1, 1)):
            with self.subTest(n_tiles=n_tiles, fallback_count=fallback_count):
                x = torch.arange(n_tiles + 1, device="cuda", dtype=torch.float32)
                expected = x + n_tiles
                expected[-1] = n_tiles
                torch.testing.assert_close(compiled(x), expected)
                site = compiled._dispatch_sites[0]
                self.assertEqual(site.fallback_call_count, fallback_count)
                self.assertEqual(len(site.cases), fallback_count + 1)
        self.assertEqual(site.cases[0].specializations[2][0], "variable_const")
        generic = dict(site.cases[1].specializations[2][1])
        self.assertTrue(generic["exclude_one"])
        self.assertEqual(generic["not_divisible"], 16)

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
        self.assertEqual(len(compiled._dispatch_sites[0].cases), 0)

    def test_routed_equivalent_cubin_across_jit_classes_zero_recompile(self):
        from trident.triton_dispatch import compute_route_key

        compiled = trident.jit(stable_b16_wrapper)
        # All sizes share the align16 JIT class and compiled body, while the
        # align32 route moves from bucket 64 to bucket 96.
        for n in (48, 64, 80, 96):
            with self.subTest(n=n):
                x = torch.arange(n, device="cuda", dtype=torch.float32)
                y, marker = compiled(x)
                torch.testing.assert_close(y, x)
                self.assertEqual(marker.item(), 16)
                site = compiled._dispatch_sites[0]
                self.assertEqual(compiled._host_jit_count, 1)
                self.assertEqual(len(site.cases), 0)
                self.assertEqual(compiled._launcher_compile_count, 1)
                self.assertEqual(compiled._dispatcher_compile_count, 1)
                self.assertEqual(compiled._sub_module_compile_count, 1)
                version = site.active_function_version
                self.assertEqual(len(version.bodies), 1)
                expected_updates = int(n in (80, 96))
                self.assertEqual(site.fallback_call_count, expected_updates)
                self.assertEqual(site.route_update_count, expected_updates)
                self.assertIsNotNone(site.function_route_spec)
                key_48 = compute_route_key(site.function_route_spec, 48)
                key_80 = compute_route_key(site.function_route_spec, 80)
                self.assertEqual(key_48, 15)
                self.assertEqual(key_80, 17)
                self.assertEqual(
                    compute_route_key(site.function_route_spec, 64), key_48
                )
                self.assertEqual(
                    compute_route_key(site.function_route_spec, 96), key_80
                )
                if expected_updates:
                    self.assertIs(version.routes[key_80], version.routes[key_48])
                else:
                    self.assertNotIn(key_80, version.routes)

    def test_small_route_boundaries_execute_dynamic_grid(self):
        for wrapper in (stable_wrapper, log_wrapper):
            with self.subTest(wrapper=wrapper.__name__):
                self.check_small_route_boundaries(wrapper)

    def check_small_route_boundaries(self, wrapper):
        from trident.triton_dispatch import compute_route_key

        compiled = trident.jit(wrapper)
        # Capture at four so four and eight share a dynamic host guard.
        order = (4, 8, 0, 1, 2, 3, 5, 16, 17, 32, 33, 48, 64, 65)
        for n in order:
            with self.subTest(n=n):
                x = torch.arange(n, device="cuda", dtype=torch.float32)
                y, marker = compiled(x)
                torch.testing.assert_close(y, x)
                if n:
                    self.assertEqual(marker.item(), 512)
                if n == 4:
                    first = compiled._dispatch_sites[0]
                    self.assertIsNotNone(first.function_route_spec)
                    four_index = compute_route_key(first.function_route_spec, 4)
                    eight_index = compute_route_key(first.function_route_spec, 8)
                    self.assertNotEqual(four_index, eight_index)
                    self.assertNotIn(eight_index, first.active_function_version.routes)
                    self.assertEqual(len(first.cases), 0)
                elif n == 8:
                    self.assertEqual(first.fallback_call_count, 1)
                    self.assertIn(eight_index, first.active_function_version.routes)
        # No newly observed joint keys remain in this complete replay.
        before = sum(site.fallback_call_count for site in compiled._dispatch_sites)
        for n in order:
            x = torch.arange(n, device="cuda", dtype=torch.float32)
            torch.testing.assert_close(compiled(x)[0], x)
        self.assertEqual(
            sum(site.fallback_call_count for site in compiled._dispatch_sites), before
        )

    def test_old_body_new_route_zero_recompile(self):
        from unittest.mock import patch

        compiled = trident.jit(stable_wrapper)
        self.check_copy(compiled, 1266)
        self.check_copy(compiled, 1248)
        site = compiled._dispatch_sites[0]
        self.assertIsNotNone(site.function_route_spec)
        self.assertIn(90, site.active_function_version.routes)
        self.assertIn(89, site.active_function_version.routes)
        self.assertEqual(len(site.cases), 0)
        self.assertEqual(len(site.active_function_version.bodies), 2)
        self.assertNotEqual(
            site.active_function_version.routes[90],
            site.active_function_version.routes[89],
        )
        counts = (
            compiled._sub_module_compile_count,
            compiled._host_jit_count,
            compiled._dispatcher_compile_count,
            compiled._launcher_compile_count,
            len(site.cases),
        )
        updates = site.route_update_count
        fallbacks = site.fallback_call_count
        module = compiled._sub_modules[0]
        entry = compiled._compiled_sub_modules[0]
        version = site.active_function_version
        with (
            patch(
                "trident.backend.compile_launcher",
                side_effect=AssertionError("data-only path must not compile launchers"),
            ) as launcher,
            patch(
                "trident.backend.ExecutionEngine",
                side_effect=AssertionError("data-only path must not create engines"),
            ) as engine,
            patch.object(
                compiled,
                "stub_compile_with_replacement",
                side_effect=AssertionError("data-only path must not compile"),
            ) as compile_trial,
        ):
            self.check_copy(compiled, 1266)
            self.assertEqual(site.fallback_call_count, fallbacks)
            self.check_copy(compiled, 1264)
            self.assertEqual(site.fallback_call_count, fallbacks + 1)
            self.assertEqual(site.route_update_count, updates + 1)
            self.assertIs(version.routes[91], version.routes[89])
            self.check_copy(compiled, 1264)
            self.check_copy(compiled, 1266)
            self.assertEqual(site.fallback_call_count, fallbacks + 1)
            launcher.assert_not_called()
            engine.assert_not_called()
            compile_trial.assert_not_called()
        self.assertEqual(
            (
                compiled._sub_module_compile_count,
                compiled._host_jit_count,
                compiled._dispatcher_compile_count,
                compiled._launcher_compile_count,
                len(site.cases),
            ),
            counts,
        )
        self.assertIs(compiled._sub_modules[0], module)
        self.assertIs(compiled._compiled_sub_modules[0], entry)
        self.assertIs(site.active_function_version, version)

    def test_routed_offset_slice_does_not_learn(self):
        from unittest.mock import patch

        from trident.triton_dispatch import execute_fallback

        compiled = trident.jit(stable_wrapper)
        self.check_copy(compiled, 48)
        site = compiled._dispatch_sites[0]
        self.assertIsNotNone(site.function_route_spec)
        original_routes = dict(site.active_function_version.routes)
        x = torch.arange(49, device="cuda", dtype=torch.float32)[1:]
        before = site.fallback_call_count
        with patch(
            "trident.triton_dispatch.execute_fallback", wraps=execute_fallback
        ) as fallback:
            y, marker = compiled(x)
        fallback.assert_called_once()
        self.assertFalse(fallback.call_args.args[-2])  # Residual miss: learn=False.
        torch.testing.assert_close(y, x)
        self.assertEqual(marker.item(), 512)
        self.assertEqual(site.fallback_call_count, before + 1)
        self.assertIsNone(compiled._pending_dispatch_update)
        self.assertEqual(len(site.cases), 0)
        self.assertEqual(site.active_function_version.routes, original_routes)
        # Residual misses run fallback every time and never install a route.
        torch.testing.assert_close(compiled(x)[0], x)
        self.assertEqual(site.fallback_call_count, before + 2)
        self.assertEqual(site.active_function_version.routes, original_routes)
        self.check_copy(compiled, 48)
        self.assertEqual(site.fallback_call_count, before + 2)

    def test_routed_new_body_compiles_only_launcher(self):
        compiled = trident.jit(stable_wrapper)
        self.check_copy(compiled, 1266)
        self.check_copy(compiled, 65)  # Publish an additional old-body route.
        site = compiled._dispatch_sites[0]
        self.assertGreaterEqual(site.route_update_count, 1)
        x = torch.arange(1266, device="cuda", dtype=torch.float16)
        torch.testing.assert_close(compiled(x)[0], x)
        self.assertEqual(len(compiled._compiled_sub_modules), 2)
        other = compiled._compiled_sub_modules[1]
        entry = compiled._compiled_sub_modules[0]
        version = site.active_function_version
        routes = dict(site.active_function_version.routes)
        counts = (
            compiled._sub_module_compile_count,
            compiled._host_jit_count,
            compiled._dispatcher_compile_count,
            compiled._launcher_compile_count,
        )
        self.check_copy(compiled, 1248)  # New aligned body for main_0.
        self.assertEqual(compiled._sub_module_compile_count, counts[0])
        self.assertEqual(compiled._host_jit_count, counts[1])
        self.assertEqual(compiled._dispatcher_compile_count, counts[2])
        self.assertIs(compiled._compiled_sub_modules[1], other)
        self.assertIs(compiled._compiled_sub_modules[0], entry)
        self.assertIs(site.active_function_version, version)
        self.assertEqual(compiled._launcher_compile_count, counts[3] + 1)
        self.assertEqual(len(site.cases), 0)
        for index, record in routes.items():
            self.assertIs(version.routes[index], record)
        self.assertIn(89, version.routes)
        self.assertIn(version.routes[89].body_key, version.bodies)
        before = site.fallback_call_count
        for n in (1266, 65, 1248):
            self.check_copy(compiled, n)
        self.assertEqual(site.fallback_call_count, before)

    def test_routed_increment_executes_once_per_call(self):
        compiled = trident.jit(routed_increment_wrapper)
        for n in (1266, 1248, 1264, 1264, 1266):
            x = torch.zeros(n, device="cuda")
            compiled(x)
            torch.testing.assert_close(x, torch.ones_like(x))
        self.assertIsNotNone(compiled._dispatch_sites[0].function_route_spec)
        x = torch.zeros(1264, device="cuda")
        compiled(x)
        compiled(x)
        torch.testing.assert_close(x, torch.full_like(x, 2))

    def test_routed_launcher_failure_preserves_map_and_published_routes(self):
        from unittest.mock import patch

        compiled = trident.jit(stable_wrapper)
        self.check_copy(compiled, 1266)
        site = compiled._dispatch_sites[0]
        module = compiled._sub_modules[0]
        entry = compiled._compiled_sub_modules[0]
        version = site.active_function_version
        routes = dict(site.active_function_version.routes)
        slots = {
            sym: cell.value
            for sym, cell in compiled._dispatcher_state.slot_cells.items()
        }
        with patch(
            "trident.backend.compile_launcher",
            side_effect=RuntimeError("routed trial failure"),
        ):
            with self.assertWarnsRegex(RuntimeWarning, "routed trial failure"):
                self.check_copy(compiled, 1248)
        self.assertIs(compiled._sub_modules[0], module)
        self.assertIs(compiled._compiled_sub_modules[0], entry)
        self.assertIs(site.active_function_version, version)
        self.assertEqual(site.active_function_version.routes, routes)
        self.assertNotIn(89, version.routes)
        self.assertEqual(
            {
                sym: cell.value
                for sym, cell in compiled._dispatcher_state.slot_cells.items()
            },
            slots,
        )
        before = site.fallback_call_count
        self.check_copy(compiled, 1266)
        self.assertEqual(site.fallback_call_count, before)

    def test_exact_key_body_sharing(self):
        compiled = trident.jit(exact_wrapper)
        for n in (16, 32, 16, 32):
            self.check_copy(compiled, n)
        site = compiled._dispatch_sites[0]
        self.assertEqual(site.fallback_call_count, 1)
        self.assertEqual(len(site.cases), 1)
        source = str(compiled._sub_modules[0])
        self.assertEqual(source.count("gpu.binary @"), 1)
        self.check_copy(compiled, 24)
        self.assertEqual(site.fallback_call_count, 2)

    def test_paired_guards_counterexample(self):
        compiled = trident.jit(stable_wrapper)
        for n in (48, 65):
            self.check_copy(compiled, n)
        site = compiled._dispatch_sites[0]
        self.assertEqual(site.fallback_call_count, 1)
        self.check_copy(compiled, 49)  # T1 + J2 was never observed.
        self.assertEqual(site.fallback_call_count, 2)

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
        self.assertEqual(compiled._host_jit_count, 2)

    def test_side_effects_and_alignment(self):
        compiled = trident.jit(increment_wrapper)
        for n in (16, 17, 16, 17):
            x = torch.zeros(n, device="cuda")
            compiled(x)
            torch.testing.assert_close(x, torch.ones_like(x))
        aligned = torch.zeros(17, device="cuda")
        compiled(aligned[:16])
        before = compiled._dispatch_sites[0].fallback_call_count
        compiled(aligned[1:17])
        torch.testing.assert_close(
            aligned,
            torch.tensor([1] + [2] * 15 + [1], device="cuda", dtype=aligned.dtype),
        )
        self.assertEqual(compiled._dispatch_sites[0].fallback_call_count, before + 1)


class DispatchTransactionTest(unittest.TestCase):
    def test_incremental_sub_module_compilation(self):
        from unittest.mock import patch

        from test.support.cuda import assert_no_cuda_leak

        compiled = trident.jit(copy_wrapper)

        def check(n, dtype=torch.float32):
            x = torch.arange(n, device="cuda", dtype=dtype)
            y, marker = compiled(x)
            torch.testing.assert_close(y, x)
            self.assertEqual(marker.item(), 16 if n <= 32 else 128)

        check(16)
        first_entry = compiled._compiled_sub_modules[0]
        first_engine = first_entry.engine
        check(16, torch.float16)
        self.assertEqual(len(compiled._sub_modules), 2)
        self.assertEqual(compiled._sub_module_compile_count, 2)
        self.assertEqual(compiled._dispatcher_compile_count, 2)
        self.assertIs(compiled._compiled_sub_modules[0], first_entry)
        self.assertIs(compiled._compiled_sub_modules[0].engine, first_engine)

        state = compiled._dispatcher_state
        executor = compiled.executor
        second_entry = compiled._compiled_sub_modules[1]
        old_slots = {sym: cell.value for sym, cell in state.slot_cells.items()}
        self.assertEqual(tuple(compiled._dispatcher.symbols()), state.needed_symbols)
        self.assertEqual(set(state.slot_cells), set(state.needed_symbols))
        check(4096)
        self.assertEqual(compiled._sub_module_compile_count, 3)
        self.assertEqual(compiled._dispatcher_compile_count, 2)
        self.assertIs(compiled._dispatcher_state, state)
        self.assertIs(compiled.executor, executor)
        self.assertIsNot(compiled._compiled_sub_modules[0].engine, first_engine)
        self.assertIs(compiled._compiled_sub_modules[1], second_entry)
        for host_id, entry in enumerate(compiled._compiled_sub_modules):
            self.assertIs(state.active_engines[host_id], entry.engine)
            for sym, ptr in entry.symbols.items():
                self.assertEqual(state.slot_cells[sym].value, ptr)
                if host_id == 0:
                    self.assertNotEqual(old_slots[sym], ptr)
                else:
                    self.assertEqual(old_slots[sym], ptr)

        def cached_calls():
            check(16)
            check(4096)
            check(16, torch.float16)

        assert_no_cuda_leak(
            self, cached_calls, torch.device("cuda", torch.cuda.current_device())
        )
        self.assertEqual(compiled._sub_module_compile_count, 3)
        self.assertEqual(compiled._dispatcher_compile_count, 2)

        old_module = compiled._sub_modules[0]
        old_entries = list(compiled._compiled_sub_modules)
        old_engines = list(state.active_engines)
        old_slots = {sym: cell.value for sym, cell in state.slot_cells.items()}
        old_cases = list(compiled._dispatch_sites[0].cases)
        with patch.object(
            compiled,
            "_compile_sub_module",
            side_effect=RuntimeError("incremental trial JIT failure"),
        ) as compile_sub_module:
            with self.assertWarnsRegex(RuntimeWarning, "incremental trial JIT failure"):
                check(17)
        compile_sub_module.assert_called_once()
        self.assertIs(compiled._sub_modules[0], old_module)
        self.assertIs(compiled._dispatcher_state, state)
        self.assertIs(compiled.executor, executor)
        for entry, old_entry in zip(
            compiled._compiled_sub_modules, old_entries, strict=True
        ):
            self.assertIs(entry, old_entry)
        for engine, old_engine in zip(state.active_engines, old_engines, strict=True):
            self.assertIs(engine, old_engine)
        self.assertEqual(
            {sym: cell.value for sym, cell in state.slot_cells.items()}, old_slots
        )
        self.assertEqual(compiled._dispatch_sites[0].cases, old_cases)
        self.assertEqual(compiled._sub_module_compile_count, 3)
        self.assertEqual(compiled._dispatcher_compile_count, 2)
        self.assertIsNone(compiled._pending_dispatch_update)
        self.assertIsNone(compiled._pending_fallback_error)
        cached_calls()

    def test_failed_rebuild_keeps_result_and_executor(self):
        from unittest.mock import patch

        compiled = trident.jit(increment_wrapper)
        first = torch.zeros(16, device="cuda")
        compiled(first)
        old_module = compiled._sub_modules[0]
        old_executor = compiled.executor
        value = torch.zeros(17, device="cuda")
        with patch.object(
            compiled,
            "stub_compile_with_replacement",
            side_effect=RuntimeError("trial JIT failure"),
        ):
            with self.assertWarnsRegex(RuntimeWarning, "trial JIT failure"):
                compiled(value)
        torch.testing.assert_close(value, torch.ones_like(value))
        self.assertIs(compiled._sub_modules[0], old_module)
        self.assertIs(compiled.executor, old_executor)
        self.assertIsNone(compiled._pending_dispatch_update)
        self.assertIsNone(compiled._pending_fallback_error)
        compiled(first)
        torch.testing.assert_close(first, torch.full_like(first, 2))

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


class Issue22MatmulTest(unittest.TestCase):
    def test_small_and_large_first(self):
        import time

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
                for _ in range(3):
                    compiled(a, b)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(20):
                    compiled(a, b)
                torch.cuda.synchronize()
                latency = (time.perf_counter() - start) / 20
                print(
                    f"Issue #22 order={order} M={m}: {'capture' if index == 0 else 'branch update'}={elapsed * 1000:.3f} ms; host JIT={compiled._last_host_jit_seconds * 1000:.3f} ms; steady={latency * 1e6:.3f} us",
                    flush=True,
                )
            self.assertEqual(compiled._host_capture_count, 1)
            self.assertEqual(compiled._host_jit_count, 2)
            self.assertEqual(compiled._dispatch_sites[0].fallback_call_count, 1)


class FlagGemsIntegrationTest(unittest.TestCase):
    def test_real_libtuner(self):
        import sys

        sys.path.insert(0, "/workspace/FlagGems/src")
        try:
            from flag_gems.utils.libentry import LibTuner, libtuner
        except ImportError as exc:
            self.skipTest(f"FlagGems unavailable: {exc}")
        global gems_copy
        gems_copy = libtuner(
            configs=[triton.Config({"BLOCK": 512})], key=["N"], strategy="align32"
        )(copy_kernel.fn)
        self.assertIsInstance(gems_copy, LibTuner)
        compiled = trident.jit(gems_wrapper)
        for n in (48, 64, 49, 50):
            x = torch.arange(n, device="cuda", dtype=torch.float32)
            y, marker = compiled(x)
            torch.testing.assert_close(y, x)
            self.assertEqual(marker.item(), 512)
        self.assertEqual(compiled._dispatch_sites[0].fallback_call_count, 1)
        self.assertEqual(compiled._host_jit_count, 1)
        self.assertIsNotNone(compiled._dispatch_sites[0].function_route_spec)
        self.assertEqual(len(compiled._dispatch_sites[0].cases), 0)
        # Cross-check the real ConfigCache key and each guard interval.
        from trident.triton_dispatch import build_tuner_guard

        for n in (0, 1, 2, 3, 4, 5, 8, 16, 17, 31, 32, 33, 48, 64, 65):
            expected = gems_copy.get_key({"N": n})[0]
            _, _, lower, upper = build_tuner_guard(gems_copy, ["N"], [n])[0]
            self.assertEqual(gems_copy.get_key({"N": lower})[0], expected)
            self.assertEqual(gems_copy.get_key({"N": upper})[0], expected)
        self.assertEqual(type(gems_copy.cache).__name__, "ConfigCache")
        mixed = libtuner(
            configs=[triton.Config({"BLOCK": 16})],
            key=["stride_am", "N", "K"],
            strategy=["align32", "log", "default"],
        )(copy_kernel.fn)
        names = ("X", "Y", "stride_am", "N", "K", "Bias")
        for stride in (0, 1, 2, 3, 4, 5, 8, 16, 17, 31, 32, 33, 48, 64, 65):
            for dtype in (torch.float16, torch.float32):
                values = (
                    torch.empty(1, dtype=dtype),
                    torch.empty(1, dtype=torch.float32),
                    stride,
                    17,
                    512,
                    None,
                )
                key = mixed.get_key(dict(zip(names, values, strict=True)))
                guards = build_tuner_guard(mixed, names, values)
                for guard in guards[:3]:
                    _, idx, lower, upper = guard
                    for boundary in (lower, upper):
                        candidate = list(values)
                        candidate[idx] = boundary
                        self.assertEqual(
                            mixed.get_key(dict(zip(names, candidate, strict=True))), key
                        )
                changed = list(values)
                changed[1] = torch.empty(1, dtype=torch.float64)
                self.assertNotEqual(
                    mixed.get_key(dict(zip(names, changed, strict=True))), key
                )


def gems_wrapper(x):
    y = torch.empty_like(x)
    marker = torch.empty((), device=x.device, dtype=torch.int32)
    gems_copy[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, marker, x.numel()
    )
    return y, marker


if __name__ == "__main__":
    unittest.main()
