# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT
"""CPU execution of the real lowered Function Map and packed installer ABI."""

import ctypes
import gc
import re
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import tvm_ffi as runtime

from trident.backend import TridentGraphModule
from trident.core import ir, register_all_dialects, register_all_passes
from trident.core.execution_engine import ExecutionEngine
from trident.core.passmanager import PassManager
from trident.ffi import Exception as TridentException
from trident.utils.runtime import find_runtime_libraries


def compile_host(
    fallback, on_destroy=None, *, fail_without_payload=False, packed=False
):
    """Build a scalar Host through the same lowering used by CUDA Hosts."""
    name = f"test.function_map.{id(fallback)}"
    runtime.register_global_func(name, fallback, override=True)
    ctx = ir.Context()
    register_all_dialects(ctx)
    register_all_passes()
    with ctx, ir.Location.unknown(ctx):
        module = ir.Module.parse(
            """
        module {
          tvm_ffi_api.func @host(%m: !tvm_ffi_abi.int) -> !tvm_ffi_api.any {
            %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int)
              cases = [] function_route = #tvm_ffi_api.function_route<site = "cpu_site", fields = [#tvm_ffi_api.route_field<operand_index = 0, min_value = 0, max_value = 2147483647, strategy = "align32", jit_mode = "align16", bit_offset = 0, bit_width = 28>], residual_guards = [], schema_indices = [0]> -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
            ^bb0(%learn: i1, %key: i64):
              %l = tvm_ffi_abi.to %learn : i1 -> !tvm_ffi_abi.bool
              %k = tvm_ffi_abi.to %key : i64 -> !tvm_ffi_abi.int
              %v = tvm_ffi_api.global.call "FALLBACK"(%l, %k) : (!tvm_ffi_abi.bool, !tvm_ffi_abi.int) -> !tvm_ffi_abi.none
              %p = FALLBACK_RESULT
              tvm_ffi_api.dispatch_yield %p : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
            }
            %ok, %value = tvm_ffi_monad.unpack %r : (!tvm_ffi_monad.result<!tvm_ffi_abi.none>) -> (i1, !tvm_ffi_api.any)
            %status, %payload = scf.if %ok -> (!tvm_ffi_abi.bool, !tvm_ffi_api.any) {
              %yes = tvm_ffi_abi.constant.bool true
              scf.yield %yes, %value : !tvm_ffi_abi.bool, !tvm_ffi_api.any
            } else {
              %exc = tvm_ffi_api.isa %value is !tvm_ffi_api.exception : !tvm_ffi_api.any
              %status2, %payload2 = scf.if %exc -> (!tvm_ffi_abi.bool, !tvm_ffi_api.any) {
                %yes = tvm_ffi_abi.constant.bool true
                scf.yield %yes, %value : !tvm_ffi_abi.bool, !tvm_ffi_api.any
              } else {
                %tls = tvm_ffi_api.isa %value is !tvm_ffi_abi.bool : !tvm_ffi_api.any
                %status3, %payload3 = scf.if %tls -> (!tvm_ffi_abi.bool, !tvm_ffi_api.any) {
                  %no = tvm_ffi_abi.constant.bool false
                  %none = tvm_ffi_abi.constant.none
                  %any = tvm_ffi_api.upcast %none : !tvm_ffi_abi.none -> !tvm_ffi_api.any
                  scf.yield %no, %any : !tvm_ffi_abi.bool, !tvm_ffi_api.any
                } else {
                  %yes = tvm_ffi_abi.constant.bool true
                  %rejection = tvm_ffi_api.exception "GuardMatch" : !tvm_ffi_api.exception
                  %any = tvm_ffi_api.upcast %rejection : !tvm_ffi_api.exception -> !tvm_ffi_api.any
                  scf.yield %yes, %any : !tvm_ffi_abi.bool, !tvm_ffi_api.any
                }
                scf.yield %status3, %payload3 : !tvm_ffi_abi.bool, !tvm_ffi_api.any
              }
              scf.yield %status2, %payload2 : !tvm_ffi_abi.bool, !tvm_ffi_api.any
            }
            tvm_ffi_api.return %status, %payload : !tvm_ffi_abi.bool, !tvm_ffi_api.any
          }
        }
        """.replace(
                "FALLBACK_RESULT",
                "tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>"
                if fail_without_payload
                else "tvm_ffi_monad.pure %v : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>",
            )
            .replace("FALLBACK", name)
            .replace(
                "%m: !tvm_ffi_abi.int",
                "%m: !tvm_ffi_abi.int, %n: !tvm_ffi_abi.int"
                if packed
                else "%m: !tvm_ffi_abi.int",
            )
            .replace(
                "triton_dispatch (%m) : (!tvm_ffi_abi.int)",
                "triton_dispatch (%m, %n) : (!tvm_ffi_abi.int, !tvm_ffi_abi.int)"
                if packed
                else "triton_dispatch (%m) : (!tvm_ffi_abi.int)",
            )
            .replace(
                "bit_width = 28>], residual_guards = [], schema_indices = [0]",
                'bit_width = 28>, #tvm_ffi_api.route_field<operand_index = 1, min_value = -2147483648, max_value = 2147483647, strategy = "jit_only", jit_mode = "align16_one", bit_offset = 28, bit_width = 2>], residual_guards = [], schema_indices = [0, 1]'
                if packed
                else "bit_width = 28>], residual_guards = [], schema_indices = [0]",
            )
        )
        PassManager.parse("builtin.module(trident-lowering-pipeline)").run(
            module.operation
        )
        lowered = str(module)
        if on_destroy is not None:
            lowered, count = re.subn(
                r"(llvm.call @trident_route_destroy\([^\n]+)",
                r"\1\n    llvm.call @test_function_map_destroyed() : () -> ()",
                lowered,
            )
            assert count == 1
            module = ir.Module.parse(
                lowered.replace(
                    "module {", "module {\n llvm.func @test_function_map_destroyed()", 1
                )
            )
        engine = ExecutionEngine(
            module, opt_level=3, shared_libs=find_runtime_libraries()
        )
        if on_destroy is not None:
            engine.raw_register_runtime(
                "test_function_map_destroyed", ctypes.cast(on_destroy, ctypes.c_void_p)
            )
        engine.initialize()
        functions = tuple(
            runtime.Function.__from_mlir_packed_safe_call__(
                engine.raw_lookup(f"__tvm_ffi_{symbol}"), keep_alive_object=engine
            )
            for symbol in ("host", "install_cpu_site", "clear_cpu_site")
        )
    return functions, lowered


class FunctionMapRuntimeTest(unittest.TestCase):
    def test_two_field_packed_route_executes_and_learns_independently(self):
        from trident.triton_dispatch import (
            FunctionRouteSpec,
            RouteFieldSpec,
            compute_function_route_key,
        )

        route = FunctionRouteSpec(
            "cpu_site",
            (
                RouteFieldSpec(0, 0, 2147483647, "align32", "align16", 0, 28),
                RouteFieldSpec(
                    1, -2147483648, 2147483647, "jit_only", "align16_one", 28, 2
                ),
            ),
            (),
            (),
            (0, 1),
        )
        misses, calls = [], []
        (host, install, clear), _ = compile_host(
            lambda *args: misses.append(args), packed=True
        )
        for values in ((1, 1), (64, 1), (64, 17), (64, 32), (129, 32)):
            key = compute_function_route_key(route, values)
            self.assertIsNone(host(*values))
            self.assertEqual(misses[-1], (True, key))
            self.assertIsNone(
                install(key, runtime.convert(lambda m, n: calls.append((m, n))))
            )
            before = len(misses)
            self.assertIsNone(host(*values))
            self.assertEqual(len(misses), before)
            self.assertEqual(calls[-1], values)
        for values in ((-1, 1), (64, 1 << 31)):
            host(*values)
            self.assertFalse(misses[-1][0])
        self.assertIsNone(clear())

    def test_classification_domain_and_lowered_ir(self):
        misses = []
        (host, install, clear), lowered = compile_host(
            lambda learn, key: misses.append((learn, key))
        )
        self.assertIn("@__tvm_ffi_install_cpu_site", lowered)
        self.assertIn("@__tvm_ffi_clear_cpu_site", lowered)
        for forbidden in (
            "gpu.binary",
            "gpu.launch_func",
            "__trident_get_routes",
            "__assert_fail",
        ):
            self.assertNotIn(forbidden, lowered)
        for m in (0, 1, 2, 3, 4, 5, 8, 16, 17, 32, 33, 48, 64, 65):
            host(m)
            row = (
                0
                if m == 0
                else 1 + (m - 1).bit_length()
                if m <= 32
                else 6 + ((m - 1) >> 5)
            )
            self.assertEqual(misses[-1], (True, (row << 1) | int(m % 16 == 0)))
        for m in (-1, 2**31):
            host(m)
            self.assertFalse(misses[-1][0])
        self.assertIsNone(clear())
        rejected = install("bad key", runtime.convert(lambda m: None))
        self.assertIsInstance(rejected, TridentException)
        self.assertEqual(rejected.get_kind(), "GuardMatch")

    def test_installed_errors_are_terminal(self):
        for kind in ("tls", "CustomErr", "GuardMiss"):
            with self.subTest(kind=kind):
                misses, calls = [], []
                (host, install, _), _ = compile_host(lambda *args: misses.append(args))

                def fail(m):
                    calls.append(m)
                    if kind == "tls":
                        raise ValueError("original TLS error")
                    return TridentException(kind)

                install(91, runtime.convert(fail))
                graph = TridentGraphModule(lambda m: m)
                graph.executor = host
                expected = (
                    "original TLS error"
                    if kind == "tls"
                    else "LauncherGuardMiss"
                    if kind == "GuardMiss"
                    else kind
                )
                if kind == "tls":
                    with self.assertRaisesRegex(ValueError, "original TLS error"):
                        host(1264)
                else:
                    result = host(1264)
                    self.assertIsInstance(result, TridentException)
                    self.assertEqual(result.get_kind(), expected)
                with patch.object(
                    graph, "compile", side_effect=AssertionError("must not retry")
                ) as compile_:
                    error_type = ValueError if kind == "tls" else RuntimeError
                    with self.assertRaisesRegex(error_type, expected):
                        graph(1264)
                    compile_.assert_not_called()
                self.assertEqual(calls, [1264, 1264])
                self.assertEqual(misses, [])

    def test_fail_without_payload_returns_guard_match(self):
        (host, _, _), _ = compile_host(lambda *args: None, fail_without_payload=True)
        result = host(1264)
        self.assertIsInstance(result, TridentException)
        self.assertEqual(result.get_kind(), "GuardMatch")

    def test_isolation_growth_idempotence_and_conflict(self):
        misses, calls = [], []
        (host, install, clear), _ = compile_host(lambda *args: misses.append(args))
        (other, _, _), _ = compile_host(lambda *args: misses.append(args))
        fn = runtime.convert(lambda m: calls.append(m))
        values = [64 + 32 * i for i in range(32)]
        keys = [((6 + ((m - 1) >> 5)) << 1) | 1 for m in values]
        for key in keys:
            install(key, fn)
            install(key, fn)
        for m in values:
            host(m)
        self.assertEqual(calls, values)
        self.assertFalse(misses)
        other(values[0])
        self.assertEqual(len(misses), 1)
        with self.assertRaisesRegex(RuntimeError, "conflict"):
            install(keys[0], runtime.convert(lambda m: None))
        for m in values:
            host(m)
        self.assertEqual(len(misses), len(values) + 1)
        self.assertIsNone(clear())

    def test_concurrent_install_and_call(self):
        misses, calls = [], []
        (host, install, _), _ = compile_host(lambda *args: misses.append(args))
        fn = runtime.convert(lambda m: calls.append(m))

        def worker(i):
            m = 64 + 32 * i
            install(((6 + ((m - 1) >> 5)) << 1) | 1, fn)
            host(m)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(40)))
        self.assertEqual(sorted(calls), [64 + 32 * i for i in range(40)])
        self.assertFalse(misses)

    def test_inflight_reader_retains_engine_until_exit(self):
        events = []
        callback = ctypes.CFUNCTYPE(None)(lambda: events.append("destroy"))
        entered, release = threading.Event(), threading.Event()

        def launch(m):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("reader release timed out")

        functions, _ = compile_host(lambda *args: None, callback)
        host, install, clear = functions
        install(91, runtime.convert(launch))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(host, 1264)
            try:
                self.assertTrue(entered.wait(10))
                del functions, host, install, clear
                gc.collect()
                self.assertEqual(events, [])
            finally:
                release.set()
            self.assertIsNone(future.result(timeout=10))
        del future
        gc.collect()
        self.assertEqual(events, ["destroy"])
        gc.collect()
        self.assertEqual(events, ["destroy"])
