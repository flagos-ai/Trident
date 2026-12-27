# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT
"""CPU execution of lowered function routes and packed installer ABI."""

import ctypes
import gc
import random
import re
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from string import Template
from types import SimpleNamespace

import torch
import tvm_ffi as runtime

from trident.core.dialects import tvm_ffi
from trident.core import ir, register_all_dialects, register_all_passes
from trident.core.execution_engine import ExecutionEngine
from trident.core.passmanager import PassManager
from trident.ffi import Exception as TridentException
from trident.triton_dispatch import (
    ArgSchema,
    LayoutCatalog,
    KernelLaunchSpec,
    emit_dynamic_hit_region,
    FunctionRouteSpec,
    IntegerClassification,
    TensorClassification,
    SingletonClassification,
    compute_route_key,
    function_route_attr,
    validate_grids,
)
from trident.utils.runtime import find_runtime_libraries


def payload(handle=1, grid=0, abi=0, *slots, device=0):
    kernel = runtime.get_global_func("trident.runtime.make_fake_kernel_entry")(
        handle, device, 80
    )
    return runtime.get_global_func("trident.runtime.make_launch_record")(
        kernel, grid, abi, (32, 1, 1), (1, 1, 1), 0, 0, *slots
    )


def compile_host(
    fallback,
    on_destroy=None,
    *,
    fail_without_payload=False,
    route=None,
    on_launch=None,
    grids=None,
    seed_specs=None,
    mock_library=None,
):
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
                (IntegerClassification(0, "align32", 0, 2147483647, divisibility=16),),
            )
        indices = range(len(route.fields))
        types = ["!tvm_ffi_abi.int"] * len(route.fields)
        for field in route.fields:
            if isinstance(field, TensorClassification):
                types[field.operand_index] = "!tvm_ffi_abi.tensor"
        module = ir.Module.parse(
            Template("""
        module {
          tvm_ffi_api.func @host($args) -> !tvm_ffi_api.any {
            %r = tvm_ffi_api.triton_dispatch ($operands) : ($types)
              function_route = $attribute -> !tvm_ffi_monad.result<!tvm_ffi_abi.none> regions {
            ^bb0(%learn: i1, $words):
              %l = tvm_ffi_abi.to %learn : i1 -> !tvm_ffi_abi.bool
              $boxing
              %v = tvm_ffi_api.global.call "$fallback"(%l, $boxed) : (!tvm_ffi_abi.bool, $word_types) -> !tvm_ffi_abi.none
              %p = $result
              tvm_ffi_api.dispatch_yield %p : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
            }, {
            ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64,
                 %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
              %miss = tvm_ffi_monad.fail : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
              tvm_ffi_api.dispatch_yield %miss : !tvm_ffi_monad.result<!tvm_ffi_abi.none>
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
        # Keep the parsed fallback and replace the placeholder hit with real launch IR.
        original = module.body.operations[0].regions[0].blocks[0].operations[0]
        with ir.InsertionPoint(original):
            dispatch = tvm_ffi.api.TritonDispatchOp(
                original.result.type,
                original.operands,
                functionRoute=function_route_attr(route),
            )
        original.regions[0].blocks[0].append_to(dispatch.regions[0])
        original.result.replace_all_uses_with(dispatch.result)
        original.operation.erase()
        one = ("const", 1)
        grids = grids or ((one, one, one),)
        specs = tuple(
            ("variable", (("kind", "i64"),))
            if t.endswith(".int")
            else (
                "variable",
                (
                    ("kind", "!llvm.ptr"),
                    ("dtype_code", 2),
                    ("dtype_bits", 32),
                    ("dtype_lanes", 1),
                ),
            )
            for t in types
        )
        site = SimpleNamespace(
            grids=grids,
            configs=tuple(SimpleNamespace(kwargs={}) for _ in grids),
            names=tuple(map(str, indices)),
            arg_schema=ArgSchema(
                tuple(indices), tuple(map(str, indices)), tuple(types), ()
            ),
            seed_spec=KernelLaunchSpec(
                specializations=seed_specs or specs,
                cubin=b"",
                arch=80,
                kernel_name="fake",
                signature=(),
                constexprs=(),
                grid=grids[0],
                block=(32, 1, 1),
                shared=0,
            ),
        )
        validate_grids(site)
        emit_dynamic_hit_region(dispatch, dispatch.operands, site, LayoutCatalog(site))
        if mock_library:
            for key in ("cuda", "supports_cluster", "supports_set_default_device"):
                module.operation.attributes[f"trident.{key}"] = ir.BoolAttr.get(False)
            module.operation.attributes["trident.dl_device_type"] = ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), 1
            )
        module.operation.verify()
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
                    "llvm.func ",
                    "llvm.func @test_function_map_destroyed()\n llvm.func ",
                    1,
                )
            )

        # Keep real v3 lookup, packing and release. Substitute only the device
        # query and CUDA call so a fake handle never reaches a GPU driver.
        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_int32))
        def device(out):
            out[0] = 0
            return 0

        @ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            *([ctypes.c_int64] * 6),
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_size_t,
        )
        def launch(handle, gx, gy, gz, bx, by, bz, shared, stream, args, extra, count):
            if on_launch:
                on_launch(handle, gx, args)

        code = str(module).replace(
            "@aoti_torch_get_current_device_index", "@test_device"
        )
        libraries = find_runtime_libraries()
        symbols = ("host", "install_cpu_site", "clear_cpu_site")
        if mock_library:
            libraries = [
                mock_library,
                *(lib for lib in libraries if "mlir_cuda_runtime" not in lib),
            ]
            symbols += ("__trident_load_kernel",)
        else:
            code = code.replace("@mgpuLaunchKernel", "@test_launch")
        engine = ExecutionEngine(
            ir.Module.parse(code), opt_level=3, shared_libs=libraries
        )
        if on_destroy is not None:
            engine.raw_register_runtime(
                "test_function_map_destroyed", ctypes.cast(on_destroy, ctypes.c_void_p)
            )
        engine.raw_register_runtime("test_launch", ctypes.cast(launch, ctypes.c_void_p))
        engine.raw_register_runtime("test_device", ctypes.cast(device, ctypes.c_void_p))
        engine.initialize()
        functions = tuple(
            runtime.Function.__from_mlir_packed_safe_call__(
                engine.raw_lookup(f"__tvm_ffi_{symbol}"),
                keep_alive_object=(engine, launch, device, on_destroy),
            )
            for symbol in symbols
        )
    return functions, lowered


class FunctionMapRuntimeTest(unittest.TestCase):
    def test_shared_loader_without_cuda(self):
        # MLIR permanently loads shared libraries into the process. A previously
        # compiled CUDA Host would shadow the four mock mgpu symbols and vice versa.
        subprocess.run([sys.executable, __file__], check=True)

    def check_mock_loader(self):
        with TemporaryDirectory() as directory:
            events = Path(directory) / "events"
            events.touch()
            library = str(Path(directory) / "mock.so")
            subprocess.run(
                [
                    "cc",
                    "-shared",
                    "-fPIC",
                    f'-DEVENTS="{events}"',
                    str(Path(__file__).with_name("mock_mgpu.c")),
                    "-o",
                    library,
                ],
                check=True,
            )
            destroyed = []
            callback = ctypes.CFUNCTYPE(None)(lambda: destroyed.append(True))
            (host, install, clear, loader), ir_text = compile_host(
                lambda *args: self.fail("unexpected miss"),
                callback,
                mock_library=library,
            )
            self.assertNotIn("mgpuSetDefaultDevice", ir_text)
            self.assertNotIn("mgpuLaunchClusterKernel", ir_text)
            self.assertIn("llvm.call @mgpuLaunchKernel(", ir_text)
            stats = runtime.get_global_func("trident.runtime.kernel_resource_stats")
            initial = stats()
            for binary, name in (
                ("bad", "f"),
                (b"a", b"f"),
                (b"", "f"),
                (b"a", ""),
                (b"a", "f\0x"),
                (b"a", "long_function\0x"),
            ):
                with self.assertRaises((ValueError, RuntimeError)):
                    loader(binary, name, 0, 80)
            self.assertEqual(events.read_text(), "")
            with self.assertRaisesRegex(RuntimeError, "mgpuModuleLoad"):
                loader(b"bad", "f", 0, 80)
            self.assertEqual(events.read_text(), "L")
            with self.assertRaisesRegex(RuntimeError, "mgpuModuleGetFunction"):
                loader(b"a\0b", "missing", 0, 80)
            self.assertEqual(events.read_text(), "LLGU")
            before = stats()
            for key in ("modules_loaded", "modules_unloaded"):
                self.assertEqual(before[key], initial[key] + 1)
            entry = loader(b"0123456789", "long_function", 0, 80)
            self.assertEqual(stats()["modules_loaded"], before["modules_loaded"] + 1)
            make = runtime.get_global_func("trident.runtime.make_launch_record")
            block = (32, 1, 1)
            with self.assertRaisesRegex((ValueError, RuntimeError), "cluster"):
                make(entry, 0, 0, block, (2, 1, 1), 0, 1)
            # Bypass creation-time checks to exercise the generated kind guard.
            fake = runtime.get_global_func("trident.runtime.make_fake_kernel_entry")(
                1, 0, 80
            )
            install(91, make(fake, 0, 0, block, (2, 1, 1), 0, 1))
            self.assertEqual(host(1264).get_kind(), "GuardMatch")
            clear()
            self.assertEqual(events.read_text(), "LLGULG")
            install(91, make(entry, 0, 0, block, (1, 1, 1), 512, 0))
            self.assertIsNone(host(1264))
            del host, install, clear, loader
            gc.collect()
            self.assertEqual(destroyed, [True])
            self.assertEqual(events.read_text(), "LLGULGK")
            del entry
            gc.collect()
            self.assertEqual(events.read_text(), "LLGULGKU")
            self.assertEqual(
                stats()["modules_unloaded"], before["modules_unloaded"] + 1
            )

    def test_python_native_word_parity_boundaries_and_random(self):
        lo, hi = -(1 << 31), (1 << 31) - 1
        route = FunctionRouteSpec(
            "cpu_site",
            (
                IntegerClassification(0, "align32", 0, hi, divisibility=16),
                IntegerClassification(1, "log", 1, hi, divisibility=16),
                IntegerClassification(2, "exact", lo, hi, divisibility=16),
                IntegerClassification(
                    3, "none", lo, hi, specialize_one=True, divisibility=16
                ),
                TensorClassification(4, divisibility=16),
            ),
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

    def test_new_modes_native_parity(self):
        lo, hi = -(1 << 63), (1 << 63) - 1
        for field, values in (
            (SingletonClassification(0), (0, 1, 999)),
            (
                TensorClassification(0, include_dtype=True),
                (torch.empty(4), torch.empty(4, dtype=torch.int32)),
            ),
            (
                IntegerClassification(
                    0, "none", lo, hi, specialize_one=True, abi_class=True
                ),
                (lo, -(1 << 31) - 1, -(1 << 31), 0, 1, 2, (1 << 31) - 1, 1 << 31, hi),
            ),
        ):
            route = FunctionRouteSpec("cpu_site", (field,))
            misses = []
            (host, _, _), _ = compile_host(
                lambda *args: misses.append(args), route=route
            )
            for value in values:
                host(value)
                self.assertEqual(
                    misses[-1], (True, *compute_route_key(route, (value,)))
                )

    def test_exact_and_tensor_alignment_share_host(self):
        route = FunctionRouteSpec(
            "cpu_site",
            (
                IntegerClassification(
                    1, "exact", -(1 << 31), (1 << 31) - 1, divisibility=16
                ),
                TensorClassification(0, include_dtype=True, divisibility=16),
            ),
        )
        misses, hits = [], []
        (host, install, _), _ = compile_host(
            lambda *args: misses.append(args),
            route=route,
            on_launch=lambda handle, gx, args: hits.append(handle),
        )
        base = torch.empty(17, dtype=torch.float32)
        aligned, offset = base[:-1], base[1:]
        for x in (aligned, offset):
            key = compute_route_key(route, (x, -16))
            self.assertIsNone(host(x, -16))
            self.assertEqual(misses[-1], (True, *key))
            record = payload(key[1] + 1)
            self.assertIsNone(install(*key, record))
        for x in (offset, aligned):
            self.assertIsNone(host(x, -16))
            self.assertEqual(hits[-1], compute_route_key(route, (x, -16))[1] + 1)
        self.assertEqual(len(misses), 2)
        self.assertIsNone(host(aligned.half(), -16))
        self.assertEqual(
            misses[-1], (True, *compute_route_key(route, (aligned.half(), -16)))
        )

    def test_two_field_route_executes_and_learns_independently(self):
        route = FunctionRouteSpec(
            "cpu_site",
            (
                IntegerClassification(0, "align32", 0, 2147483647, divisibility=16),
                IntegerClassification(
                    1,
                    "none",
                    -2147483648,
                    2147483647,
                    specialize_one=True,
                    divisibility=16,
                ),
            ),
        )
        misses, hits = [], []
        (host, install, clear), _ = compile_host(
            lambda *args: misses.append(args),
            route=route,
            on_launch=lambda handle, gx, args: hits.append(handle),
        )
        for values in ((1, 1), (64, 1), (64, 17), (64, 32), (129, 32)):
            key = compute_route_key(route, values)
            self.assertIsNone(host(*values))
            self.assertEqual(misses[-1], (True, *key))
            self.assertIsNone(install(*key, payload(len(misses))))
            before = len(misses)
            self.assertIsNone(host(*values))
            self.assertEqual(len(misses), before)
            self.assertEqual(hits[-1], len(misses))
        for values in ((-1, 1), (64, 1 << 31)):
            host(*values)
            self.assertEqual(misses[-1], (False, 0, 0))
        self.assertIsNone(clear())

    def test_more_than_sixteen_words(self):
        values = tuple(range(20))
        route = FunctionRouteSpec(
            "cpu_site",
            tuple(IntegerClassification(i, "exact", 0, 1024) for i in values),
        )
        calls = []
        (host, install, _), _ = compile_host(
            lambda *args: calls.append(args), route=route
        )
        self.assertIsNone(host(*values))
        self.assertIsNone(install(*values, payload()))
        self.assertIsNone(host(*values))
        self.assertEqual(calls, [(True, *values)])

    def test_full_width_words_survive_fallback_and_install(self):
        maximum = (1 << 63) - 1
        route = FunctionRouteSpec(
            "cpu_site",
            tuple(IntegerClassification(i, "exact", 0, maximum) for i in range(3)),
        )
        misses, hits = [], []
        (host, install, _), _ = compile_host(
            lambda *args: misses.append(args),
            route=route,
            on_launch=lambda handle, gx, args: hits.append(handle),
        )
        key = (maximum, 0, 1 << 60)
        self.assertIsNone(host(*key))
        self.assertEqual(misses, [(True, *key)])
        self.assertIsNone(install(*key, payload()))
        self.assertIsNone(host(*key))
        self.assertEqual(hits, [1])
        self.assertEqual(len(misses), 1)

    def test_colliding_hashes_select_distinct_kernels(self):
        route = FunctionRouteSpec(
            "cpu_site",
            tuple(
                IntegerClassification(i, "exact", 0, (1 << 63) - 1) for i in range(2)
            ),
        )
        misses, hits = [], []
        (host, install, _), _ = compile_host(
            lambda *args: misses.append(args),
            route=route,
            on_launch=lambda handle, gx, args: hits.append(handle),
        )
        # Cancel each first-word difference in the second XOR. All three
        # tuples then have identical input to the final multiply and fold.
        seed = 0xCBF29CE484222325 ^ 2

        def mix(word):
            return ((seed ^ word) * 0x100000001B3) & ((1 << 64) - 1)

        a, b, c = [(i, mix(0) ^ mix(i)) for i in range(3)]
        self.assertIsNone(install(*a, payload(1)))
        self.assertIsNone(install(*b, payload(2)))
        for key in (b, c, a):
            self.assertIsNone(host(*key))
        self.assertEqual(hits, [2, 1])
        self.assertEqual(misses, [(True, *c)])

    def test_classification_domain_and_lowered_ir(self):
        misses = []
        (host, install, clear), lowered = compile_host(
            lambda learn, key: misses.append((learn, key))
        )
        self.assertIn("@__tvm_ffi_install_cpu_site", lowered)
        self.assertIn("@__tvm_ffi_clear_cpu_site", lowered)
        for symbol in (
            "trident_route_lookup_v3",
            "trident_route_release_v3",
            "trident_route_install_v3",
            "mgpuLaunchKernel",
            "trident_route_slot_map_v3",
        ):
            self.assertIn(f"llvm.call @{symbol}(", lowered)
        self.assertNotIn("@trident_route_try_call_v2", lowered)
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
        rejected = install("bad key", payload())
        self.assertIsInstance(rejected, TridentException)
        self.assertEqual(rejected.get_kind(), "GuardMatch")

    def test_device_mismatch_releases_lease_without_launch(self):
        misses, hits = [], []
        (host, install, clear), _ = compile_host(
            lambda *args: misses.append(args), on_launch=lambda *args: hits.append(args)
        )
        use_count = runtime.get_global_func("testing.object_use_count")
        for record in (payload(device=1), payload(1, 0, -1, (0,), 4, device=1)):
            refs = use_count(record)
            self.assertIsNone(install(91, record))
            self.assertEqual(host(1264).get_kind(), "GuardMatch")
            self.assertEqual((misses, hits), ([], []))
            # A leaked lease would retain the entry and its record after clear.
            self.assertIsNone(clear())
            self.assertEqual(use_count(record), refs)

    def test_zero_grid_skips_launch_and_releases(self):
        calls = []
        one = ("const", 1)
        (host, install, clear), _ = compile_host(
            lambda *args: calls.append(args),
            grids=((("const", 0), one, one),),
            on_launch=lambda *args: calls.append(args),
        )
        record = payload()
        count = runtime.get_global_func("testing.object_use_count")
        refs = count(record)
        install(91, record)
        self.assertIsNone(host(1264))
        clear()
        self.assertEqual(count(record), refs)
        self.assertEqual(calls, [])

    def test_unknown_ids_are_terminal(self):
        misses, hits = [], []
        (host, install, clear), _ = compile_host(
            lambda *args: misses.append(args), on_launch=lambda *args: hits.append(args)
        )
        for grid, abi in ((1, 0), (0, 1)):
            install(91, payload(1, grid, abi))
            self.assertEqual(host(1264).get_kind(), "GuardMatch")
            clear()
        self.assertEqual((misses, hits), ([], []))

    def test_hit_trusts_installed_key_and_materializes_indexed_i64(self):
        hits, misses = [], []
        route = FunctionRouteSpec(
            "cpu_site",
            (IntegerClassification(0, "exact", 0, (1 << 63) - 1),),
        )

        def record(handle, gx, args):
            hits.append(
                (
                    handle,
                    ctypes.c_int64.from_address(args[0]).value if handle == 2 else None,
                )
            )

        (host, install, _), _ = compile_host(
            lambda *args: misses.append(args),
            route=route,
            seed_specs=(("constant", 1),),
            on_launch=record,
        )
        direct = payload()
        install(1, direct)
        install(2, direct)
        wide = (1 << 40) + 5
        install(wide, payload(2, 0, -1, (1,), 4))
        self.assertIsNone(host(1))
        # The fake installer deliberately maps a second key to the direct
        # layout. No seed == 1 predicate remains on a native hit.
        self.assertIsNone(host(2))
        self.assertIsNone(host(wide))
        self.assertEqual(hits, [(1, None), (1, None), (2, wide)])
        self.assertFalse(misses)

    def test_selected_grid_and_indexed_width(self):
        one = ("const", 1)
        n = ("operand", 0)
        hits = []
        (host, install, clear), _ = compile_host(
            lambda *args: self.fail("unexpected miss"),
            grids=((("const", 0), one, one), (n, one, one)),
            on_launch=lambda handle, gx, args: hits.append(
                (gx, ctypes.c_int32.from_address(args[0]).value)
            ),
        )
        install(91, payload())
        self.assertIsNone(host(1264))
        self.assertFalse(hits)
        clear()
        install(91, payload(1, 1, -1, (0,), 4))
        host(1264)
        self.assertEqual(hits, [(1264, 1264)])
        clear()

    def test_fail_without_payload_returns_guard_match(self):
        (host, _, _), _ = compile_host(lambda *args: None, fail_without_payload=True)
        result = host(1264)
        self.assertIsInstance(result, TridentException)
        self.assertEqual(result.get_kind(), "GuardMatch")

    def test_isolation_growth_idempotence_and_conflict(self):
        misses, calls = [], []
        (host, install, clear), _ = compile_host(
            lambda *args: misses.append(args),
            on_launch=lambda handle, gx, args: calls.append(
                ctypes.c_int64.from_address(args[0]).value
            ),
        )
        (other, _, _), _ = compile_host(lambda *args: misses.append(args))
        fn = payload()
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
            install(keys[0], payload())
        for m in values:
            host(m)
        self.assertEqual(len(misses), len(values) + 1)
        self.assertIsNone(clear())

    def test_inflight_reader_retains_engine_until_exit(self):
        events = []
        callback = ctypes.CFUNCTYPE(None)(lambda: events.append("destroy"))

        def launch(*args):
            nonlocal functions, host, install, clear
            del functions, host, install, clear
            gc.collect()
            self.assertEqual(events, [])

        functions, _ = compile_host(lambda *args: None, callback, on_launch=launch)
        host, install, clear = functions
        install(91, payload())
        self.assertIsNone(host(1264))
        gc.collect()
        self.assertEqual(events, ["destroy"])
        gc.collect()
        self.assertEqual(events, ["destroy"])


if __name__ == "__main__":
    FunctionMapRuntimeTest().check_mock_loader()
