# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT
"""CPU execution of the real lowered Function Map and packed installer ABI."""

import ctypes
import gc
import random
import re
import unittest
from string import Template
from unittest.mock import patch

import torch
import tvm_ffi as runtime

from trident.backend import TridentGraphModule
from trident.core import ir, register_all_dialects, register_all_passes
from trident.core.execution_engine import ExecutionEngine
from trident.core.passmanager import PassManager
from trident.ffi import Exception as TridentException
from trident.triton_dispatch import (
    FunctionRouteSpec,
    RouteFieldSpec,
    compute_route_key,
    function_route_attr,
)
from trident.utils.runtime import find_runtime_libraries


def compile_host(fallback, on_destroy=None, *, fail_without_payload=False, route=None):
    """Build a CPU Host through the same lowering used by CUDA Hosts."""
    name = f"test.function_map.{id(fallback)}"
    runtime.register_global_func(name, fallback, override=True)
    ctx = ir.Context()
    register_all_dialects(ctx)
    register_all_passes()
    with ctx, ir.Location.unknown(ctx):
        if route is None:
            route = FunctionRouteSpec(
                "cpu_site",
                (RouteFieldSpec(0, 0, 2147483647, "align32", "align16"),),
                (),
                (),
                (0,),
            )
        indices = range(len(route.fields))
        types = ["!tvm_ffi_abi.int"] * len(route.fields)
        for field in route.fields:
            if field.strategy == "ptr_align16":
                types[field.operand_index] = "!tvm_ffi_abi.tensor"
        module = ir.Module.parse(
            Template("""
        module {
          tvm_ffi_api.func @host($args) -> !tvm_ffi_api.any {
            %r = tvm_ffi_api.triton_dispatch ($operands) : ($types)
              cases = [] function_route = $attribute -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
            ^bb0(%learn: i1, $words):
              %l = tvm_ffi_abi.to %learn : i1 -> !tvm_ffi_abi.bool
              $boxing
              %v = tvm_ffi_api.global.call "$fallback"(%l, $boxed) : (!tvm_ffi_abi.bool, $word_types) -> !tvm_ffi_abi.none
              %p = $result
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
        """).substitute(
                args=", ".join(f"%arg{i}: {types[i]}" for i in indices),
                operands=", ".join(f"%arg{i}" for i in indices),
                types=", ".join(types),
                word_types=", ".join("!tvm_ffi_abi.int" for i in indices),
                attribute=function_route_attr(route),
                words=", ".join(f"%w{i}: i64" for i in indices),
                boxing="\n".join(
                    f"%k{i} = tvm_ffi_abi.to %w{i} : i64 -> !tvm_ffi_abi.int"
                    for i in indices
                ),
                boxed=", ".join(f"%k{i}" for i in indices),
                fallback=name,
                result="tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>"
                if fail_without_payload
                else "tvm_ffi_monad.pure %v : (!tvm_ffi_abi.none) -> !tvm_ffi_monad.result<!tvm_ffi_abi.none>",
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
    def test_python_native_word_parity_boundaries_and_random(self):
        lo, hi = -(1 << 31), (1 << 31) - 1
        route = FunctionRouteSpec(
            "cpu_site",
            (
                RouteFieldSpec(0, 0, hi, "align32", "align16"),
                RouteFieldSpec(1, 1, hi, "log", "align16"),
                RouteFieldSpec(2, lo, hi, "exact", "align16"),
                RouteFieldSpec(3, lo, hi, "jit_only", "align16_one"),
                RouteFieldSpec(4, 0, 0, "ptr_align16", "align16"),
            ),
            (),
            (),
            (0, 1, 2, 3, 4),
        )
        misses = []
        (host, _, _), _ = compile_host(lambda *args: misses.append(args), route=route)
        base = torch.empty(17, dtype=torch.float32, device="cpu")
        aligned, unaligned = base[:-1], base[1:]
        self.assertEqual(aligned.data_ptr() % 16, 0)
        self.assertNotEqual(unaligned.data_ptr() % 16, 0)

        def check(values, valid):
            with self.subTest(integers=values[:4], offset=values[4].storage_offset()):
                key = compute_route_key(route, values)
                misses.clear()
                self.assertIsNone(host(*values))
                self.assertEqual(len(misses), 1)
                if valid:
                    self.assertIsNotNone(key)
                    self.assertEqual(misses[0], (True, *key))
                else:
                    self.assertIsNone(key)
                    self.assertFalse(misses[0][0])

        boundaries = (0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1264, 1266, lo, hi)
        for i, minimum in enumerate((0, 1, lo, lo)):
            for value in (*boundaries, -1, lo - 1, hi + 1):
                integers = [33, 16, -17, 1]
                integers[i] = value
                for tensor in (aligned, unaligned):
                    check((*integers, tensor), minimum <= value <= hi)

        rng = random.Random(42)
        for _ in range(20):
            check(
                (
                    rng.randint(0, hi),
                    rng.randint(1, hi),
                    rng.randint(lo, hi),
                    rng.randint(lo, hi),
                    rng.choice((aligned, unaligned)),
                ),
                True,
            )

    def test_exact_and_tensor_alignment_share_host(self):
        route = FunctionRouteSpec(
            "cpu_site",
            (
                RouteFieldSpec(1, -(1 << 31), (1 << 31) - 1, "exact", "align16"),
                RouteFieldSpec(0, 0, 0, "ptr_align16", "align16"),
            ),
            (),
            (
                "#tvm_ffi_api.operand_guard<index = 0, guard = "
                "#tvm_ffi_api.variable_specialization<kind = !llvm.ptr, "
                "dtype_code = 2, dtype_bits = 32, dtype_lanes = 1>>",
            ),
            (0, 1),
        )
        misses, hits = [], []
        (host, install, _), _ = compile_host(
            lambda *args: misses.append(args), route=route
        )
        base = torch.empty(17, dtype=torch.float32)
        aligned, offset = base[:-1], base[1:]
        for x in (aligned, offset):
            key = compute_route_key(route, (x, -16))
            self.assertIsNone(host(x, -16))
            self.assertEqual(misses[-1], (True, *key))
            launcher = runtime.convert(lambda tensor, n, k=key: hits.append(k))
            self.assertIsNone(install(*key, launcher))
        for x in (offset, aligned):
            self.assertIsNone(host(x, -16))
            self.assertEqual(hits[-1], compute_route_key(route, (x, -16)))
        self.assertEqual(len(misses), 2)
        self.assertIsNone(host(aligned.half(), -16))
        self.assertEqual(misses[-1], (False, 0, 0))

    def test_two_field_route_executes_and_learns_independently(self):
        route = FunctionRouteSpec(
            "cpu_site",
            (
                RouteFieldSpec(0, 0, 2147483647, "align32", "align16"),
                RouteFieldSpec(1, -2147483648, 2147483647, "jit_only", "align16_one"),
            ),
            (),
            (),
            (0, 1),
        )
        misses, calls = [], []
        (host, install, clear), _ = compile_host(
            lambda *args: misses.append(args), route=route
        )
        for values in ((1, 1), (64, 1), (64, 17), (64, 32), (129, 32)):
            key = compute_route_key(route, values)
            self.assertIsNone(host(*values))
            self.assertEqual(misses[-1], (True, *key))
            self.assertIsNone(
                install(*key, runtime.convert(lambda m, n: calls.append((m, n))))
            )
            before = len(misses)
            self.assertIsNone(host(*values))
            self.assertEqual(len(misses), before)
            self.assertEqual(calls[-1], values)
        for values in ((-1, 1), (64, 1 << 31)):
            host(*values)
            self.assertEqual(misses[-1], (False, 0, 0))
        self.assertIsNone(clear())

    def test_full_width_words_survive_fallback_and_install(self):
        maximum = (1 << 63) - 1
        route = FunctionRouteSpec(
            "cpu_site",
            tuple(RouteFieldSpec(i, 0, maximum, "exact", "none") for i in range(3)),
            (),
            (),
            (0, 1, 2),
        )
        misses, hits = [], []
        (host, install, _), _ = compile_host(
            lambda *args: misses.append(args), route=route
        )
        key = (maximum, 0, 1 << 60)
        self.assertIsNone(host(*key))
        self.assertEqual(misses, [(True, *key)])
        self.assertIsNone(
            install(*key, runtime.convert(lambda *args: hits.append(args)))
        )
        self.assertIsNone(host(*key))
        self.assertEqual(hits, [key])
        self.assertEqual(len(misses), 1)

    def test_colliding_hashes_select_distinct_launchers(self):
        route = FunctionRouteSpec(
            "cpu_site",
            tuple(
                RouteFieldSpec(i, 0, (1 << 63) - 1, "exact", "none") for i in range(2)
            ),
            (),
            (),
            (0, 1),
        )
        misses, hits = [], []
        (host, install, _), _ = compile_host(
            lambda *args: misses.append(args), route=route
        )
        # Cancel each first-word difference in the second XOR. All three
        # tuples then have identical input to the final multiply and fold.
        seed = 0xCBF29CE484222325 ^ 2

        def mix(word):
            return ((seed ^ word) * 0x100000001B3) & ((1 << 64) - 1)

        a, b, c = [(i, mix(0) ^ mix(i)) for i in range(3)]
        self.assertIsNone(install(*a, runtime.convert(lambda *_: hits.append("a"))))
        self.assertIsNone(install(*b, runtime.convert(lambda *_: hits.append("b"))))
        for key in (b, c, a):
            self.assertIsNone(host(*key))
        self.assertEqual(hits, ["b", "a"])
        self.assertEqual(misses, [(True, *c)])

    def test_classification_domain_and_lowered_ir(self):
        misses = []
        (host, install, clear), lowered = compile_host(
            lambda learn, key: misses.append((learn, key))
        )
        self.assertIn("@__tvm_ffi_install_cpu_site", lowered)
        self.assertIn("@__tvm_ffi_clear_cpu_site", lowered)
        self.assertIn("llvm.call @trident_route_try_call_v2(", lowered)
        self.assertIn("llvm.call @trident_route_install_v2(", lowered)
        self.assertNotIn("@trident_route_lookup", lowered)
        self.assertNotIn("@trident_route_hash", lowered)
        for forbidden in (
            "@trident_route_try_call(",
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

    def test_native_launcher_failure_without_tls_error_is_terminal(self):
        misses, calls = [], []
        (host, install, _), _ = compile_host(lambda *args: misses.append(args))

        @ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        )
        def fail(handle, args, nargs, out):
            calls.append(nargs)
            return -1

        launcher = runtime.Function.__from_extern_c__(
            ctypes.cast(fail, ctypes.c_void_p).value, keep_alive_object=fail
        )
        install(91, launcher)
        set_error = ctypes.CDLL(
            runtime.libinfo.find_libtvm_ffi()
        ).TVMFFIErrorSetRaisedFromCStr
        set_error.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        set_error.restype = None
        for stale in (False, True):
            with self.subTest(stale=stale):
                if stale:
                    set_error(b"ValueError", b"stale TLS error")
                with self.assertRaisesRegex(
                    RuntimeError, "trident launcher returned non-zero status"
                ):
                    host(1264)
        self.assertEqual(calls, [1, 1])
        self.assertEqual(misses, [])

    def test_unexpected_launcher_return_is_terminal(self):
        misses, calls = [], []
        (host, install, _), _ = compile_host(lambda *args: misses.append(args))

        def launch(m):
            calls.append(m)
            return 42

        self.assertIsNone(install(91, runtime.convert(launch)))
        with self.assertRaisesRegex(
            TypeError, "trident launcher returned unexpected non-None value"
        ):
            host(1264)
        self.assertEqual(calls, [1264])
        self.assertEqual(misses, [])

    def test_launcher_return_type_error_survives_result_destructor(self):
        misses, destroyed = [], []
        (host, install, _), _ = compile_host(lambda *args: misses.append(args))
        set_error = ctypes.CDLL(
            runtime.libinfo.find_libtvm_ffi()
        ).TVMFFIErrorSetRaisedFromCStr
        set_error.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        set_error.restype = None

        class Result:
            def __call__(self):
                pass

            def __del__(self):
                set_error(b"ValueError", b"error in destructor")
                destroyed.append(True)

        def launch(m):
            return runtime.convert(Result())

        self.assertIsNone(install(91, runtime.convert(launch)))
        with self.assertRaisesRegex(TypeError, "unexpected non-None"):
            host(1264)
        self.assertEqual(destroyed, [True])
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

    def test_inflight_reader_retains_engine_until_exit(self):
        events = []
        callback = ctypes.CFUNCTYPE(None)(lambda: events.append("destroy"))

        def launch(m):
            nonlocal functions, host, install, clear
            del functions, host, install, clear
            gc.collect()
            self.assertEqual(events, [])

        functions, _ = compile_host(lambda *args: None, callback)
        host, install, clear = functions
        install(91, runtime.convert(launch))
        self.assertIsNone(host(1264))
        gc.collect()
        self.assertEqual(events, ["destroy"])
        gc.collect()
        self.assertEqual(events, ["destroy"])
