# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Multi-backend compilation, ABI, and isolated execution contracts."""

from __future__ import annotations

import importlib.metadata as im
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import tvm_ffi

from trident.core import ir
from trident.triton_dispatch import KernelLaunchSpec, supported_launch
from trident.utils import runtime as runtime_utils

from test.support.ir import new_context

REPO_ROOT = Path(__file__).resolve().parents[2]

MOCK_HCU_RUNTIME_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
  int load_calls;
  int get_fn_calls;
  int launch_calls;
  int unload_calls;
  int fail_load;
  int fail_get_fn;
  size_t last_binary_size;
  char last_binary[64];
  char last_name[64];
  intptr_t last_grid[3];
  intptr_t last_block[3];
  int32_t last_shared;
  uintptr_t last_stream;
  size_t last_param_count;
  int64_t last_params[8];
} MockState;

static MockState g_state;
static int g_module_sentinel = 0x1234;
static int g_function_sentinel = 0x5678;

/* Export ONLY the exact 4 mgpu symbols provided by libTridentHcuRuntime.so.
 * Deliberately omit mgpuSetDefaultDevice and mgpuLaunchClusterKernel so any
 * accidental reference fails JIT symbol resolution immediately. */

void *mgpuModuleLoad(void *data, size_t size) {
  g_state.load_calls += 1;
  g_state.last_binary_size = size;
  size_t copy = size < sizeof(g_state.last_binary) - 1
                    ? size
                    : sizeof(g_state.last_binary) - 1;
  if (data && copy)
    memcpy(g_state.last_binary, data, copy);
  g_state.last_binary[copy] = '\0';
  if (g_state.fail_load)
    return NULL;
  return &g_module_sentinel;
}

void mgpuModuleUnload(void *module) {
  if (module == &g_module_sentinel)
    g_state.unload_calls += 1;
}

void *mgpuModuleGetFunction(void *module, const char *name) {
  if (module != &g_module_sentinel || !name)
    return NULL;
  g_state.get_fn_calls += 1;
  strncpy(g_state.last_name, name, sizeof(g_state.last_name) - 1);
  g_state.last_name[sizeof(g_state.last_name) - 1] = '\0';
  if (g_state.fail_get_fn)
    return NULL;
  return &g_function_sentinel;
}

void mgpuLaunchKernel(void *function, intptr_t gx, intptr_t gy, intptr_t gz,
                      intptr_t bx, intptr_t by, intptr_t bz, int32_t shared,
                      void *stream, void **parameters, void **extra,
                      size_t count) {
  (void)extra;
  if (function != &g_function_sentinel)
    return;
  g_state.launch_calls += 1;
  g_state.last_grid[0] = gx;
  g_state.last_grid[1] = gy;
  g_state.last_grid[2] = gz;
  g_state.last_block[0] = bx;
  g_state.last_block[1] = by;
  g_state.last_block[2] = bz;
  g_state.last_shared = shared;
  g_state.last_stream = (uintptr_t)stream;
  g_state.last_param_count = count;
  size_t n = count < 8 ? count : 8;
  for (size_t i = 0; i < n; ++i) {
    g_state.last_params[i] =
        parameters && parameters[i] ? *(const int64_t *)parameters[i] : -1;
  }
}

MockState *mock_hcu_state(void) { return &g_state; }
"""

STUB_HIP_RUNTIME_H = r"""
#pragma once
#include <stdint.h>
typedef int hipError_t;
static constexpr hipError_t hipSuccess = 0;
typedef void *hipModule_t;
typedef void *hipFunction_t;
typedef void *hipStream_t;
extern "C" {
const char *hipGetErrorString(hipError_t);
hipError_t hipModuleLoadData(hipModule_t *, const void *);
hipError_t hipModuleUnload(hipModule_t);
hipError_t hipModuleGetFunction(hipFunction_t *, hipModule_t, const char *);
hipError_t hipModuleLaunchKernel(hipFunction_t, uint32_t, uint32_t, uint32_t,
                                 uint32_t, uint32_t, uint32_t, uint32_t,
                                 hipStream_t, void **, void **);
}
"""

HCU_SUBPROCESS_HARNESS = r"""
import ctypes
import gc
import importlib.metadata as im
import sys
from pathlib import Path
from unittest import mock

import torch
import tvm_ffi

from trident.core import (
    ir,
    passmanager,
    register_all_dialects,
    register_all_passes,
)
from trident.core.execution_engine import ExecutionEngine
from trident.utils import runtime as runtime_utils

mock_lib_path = sys.argv[1]


class MockState(ctypes.Structure):
    _fields_ = [
        ("load_calls", ctypes.c_int),
        ("get_fn_calls", ctypes.c_int),
        ("launch_calls", ctypes.c_int),
        ("unload_calls", ctypes.c_int),
        ("fail_load", ctypes.c_int),
        ("fail_get_fn", ctypes.c_int),
        ("last_binary_size", ctypes.c_size_t),
        ("last_binary", ctypes.c_char * 64),
        ("last_name", ctypes.c_char * 64),
        ("last_grid", ctypes.c_ssize_t * 3),
        ("last_block", ctypes.c_ssize_t * 3),
        ("last_shared", ctypes.c_int32),
        ("last_stream", ctypes.c_size_t),
        ("last_param_count", ctypes.c_size_t),
        ("last_params", ctypes.c_int64 * 8),
    ]


MLIR_SOURCE = r'''
#field = #tvm_ffi_api.integer_classification<operand_index = 0, bucket = "exact", min_value = 0, max_value = 9223372036854775807>
#i64 = #tvm_ffi_api.variable_specialization<kind = i64>
!result = !tvm_ffi_monad.result<!tvm_ffi_abi.none>

module {
  tvm_ffi_api.func @host(%m: !tvm_ffi_abi.int) -> !tvm_ffi_abi.bool {
    %r = tvm_ffi_api.triton_dispatch (%m) : (!tvm_ffi_abi.int)
      function_route = #tvm_ffi_api.function_route<site = "hcu_site", fields = [#field]> -> !result regions {
    ^bb0(%learn: i1, %word: i64):
      %none = tvm_ffi_abi.constant.none
      %pure = tvm_ffi_monad.pure %none : (!tvm_ffi_abi.none) -> !result
      tvm_ffi_api.dispatch_yield %pure : !result
    }, {
    ^bb0(%fn: !llvm.ptr, %grid: i64, %abi: i64, %bx: i64, %by: i64, %bz: i64, %cx: i64, %cy: i64, %cz: i64, %shared: i64, %kind: i64, %lease: !llvm.ptr, %device: i64):
      %one = arith.constant 1 : i64
      %neg = arith.constant -1 : i64
      %indexed = arith.cmpi eq, %abi, %neg : i64
      %c100 = arith.constant 100 : i64
      %c200 = arith.constant 200 : i64
      %m64 = tvm_ffi_abi.get %m : !tvm_ffi_abi.int -> i64
      %launch = scf.if %indexed -> (!result) {
        %i = tvm_ffi_api.dynamic_indexed_kernel_launch %lease, %fn, %grid, %one, %one, %bx, %by, %bz, %cx, %cy, %cz, %shared, %kind, %device, %m64, %c100, %c200
          {specializations = [#i64, #i64, #i64]} : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> !result
        scf.yield %i : !result
      } else {
        %d = tvm_ffi_api.dynamic_kernel_launch %fn, %grid, %one, %one, %bx, %by, %bz, %cx, %cy, %cz, %shared, %kind, %device, %m64, %c100
          {specializations = [#i64, #i64]} : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64) -> !result
        scf.yield %d : !result
      }
      tvm_ffi_api.dispatch_yield %launch : !result
    }
    %ok, %_val = tvm_ffi_monad.unpack %r : (!result) -> (i1, !tvm_ffi_api.any)
    %flag = tvm_ffi_abi.to %ok : i1 -> !tvm_ffi_abi.bool
    %always_ok = tvm_ffi_abi.constant.bool true
    %flag_any = tvm_ffi_api.upcast %flag : !tvm_ffi_abi.bool -> !tvm_ffi_api.any
    tvm_ffi_api.return %always_ok, %flag_any : !tvm_ffi_abi.bool, !tvm_ffi_api.any
  }
}
'''

# Import trident.ffi so libTridentFFI.so is registered with TVM FFI.
import trident.ffi  # noqa: F401, E402

package_dir = (im.distribution("trident")._path.parent / "trident").resolve()
shared_libs = [
    str(package_dir / "lib" / "libTridentFFI.so"),
    mock_lib_path,
    str(torch._C.__file__),
    tvm_ffi.libinfo.find_libtvm_ffi(),
]

mock_lib = ctypes.CDLL(mock_lib_path)
mock_lib.mock_hcu_state.restype = ctypes.POINTER(MockState)

register_all_passes()
with mock.patch.object(runtime_utils, "FLAGTREE_BACKEND", "hcu"):
    ctx = ir.Context()
    register_all_dialects(ctx)
    ctx.allow_unregistered_dialects = False
    with ctx, ir.Location.unknown(ctx):
        module = ir.Module.parse(MLIR_SOURCE)
        runtime_utils.configure_gpu_runtime(module)
        passmanager.PassManager.parse(
            "builtin.module(trident-lowering-pipeline)"
        ).run(module.operation)
        lowered_ir = str(module)
        assert "mgpuSetDefaultDevice" not in lowered_ir, lowered_ir
        assert "mgpuLaunchClusterKernel" not in lowered_ir, lowered_ir

    engine = ExecutionEngine(module, opt_level=2, shared_libs=shared_libs)
    engine.initialize()

    def bind(symbol: str):
        ptr = engine.raw_lookup(f"__tvm_ffi_{symbol}")
        assert ptr, f"missing symbol: __tvm_ffi_{symbol}"
        return tvm_ffi.Function.__from_mlir_packed_safe_call__(
            ptr, keep_alive_object=engine
        )

    loader = bind("__trident_load_kernel")
    installer = bind("install_hcu_site")
    clearer = bind("clear_hcu_site")
    host = bind("host")

    device_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    arch_id = runtime_utils.kernel_arch_id("gfx928")
    payload_bytes = b"\x7fELF_FAKE_HSACO_HCU"
    entry = loader(payload_bytes, "mock_hcu_kernel", device_idx, arch_id)

    state = mock_lib.mock_hcu_state().contents
    assert state.load_calls == 1, state.load_calls
    assert state.get_fn_calls == 1, state.get_fn_calls
    assert state.last_binary_size == len(payload_bytes), state.last_binary_size
    assert state.last_binary == payload_bytes, state.last_binary
    assert state.last_name == b"mock_hcu_kernel", state.last_name

    make_record = tvm_ffi.get_global_func("trident.runtime.make_launch_record")

    # Cluster launch must be rejected when supports_cluster=false.
    try:
        make_record(entry, 0, 0, (64, 1, 1), (2, 1, 1), 0, 1)
    except (RuntimeError, ValueError) as exc:
        assert "does not support cluster launch" in str(exc), str(exc)
    else:
        raise AssertionError("expected cluster launch to be rejected on HCU")

    # Error path 1: mgpuModuleLoad failure must raise without leaking or unloading.
    state_ptr = mock_lib.mock_hcu_state()
    state_ptr.contents.fail_load = 1
    try:
        loader(payload_bytes, "mock_hcu_kernel", device_idx, arch_id)
    except RuntimeError as exc:
        assert "mgpuModuleLoad failed" in str(exc), str(exc)
    else:
        raise AssertionError("expected mgpuModuleLoad failure")
    finally:
        state_ptr.contents.fail_load = 0
    assert state_ptr.contents.unload_calls == 0, state_ptr.contents.unload_calls

    # Error path 2: mgpuModuleGetFunction failure must immediately unload module.
    state_ptr.contents.fail_get_fn = 1
    try:
        loader(payload_bytes, "missing_symbol", device_idx, arch_id)
    except RuntimeError as exc:
        assert "mgpuModuleGetFunction failed" in str(exc), str(exc)
    else:
        raise AssertionError("expected mgpuModuleGetFunction failure")
    finally:
        state_ptr.contents.fail_get_fn = 0
    assert state_ptr.contents.unload_calls == 1, state_ptr.contents.unload_calls

    if torch.cuda.is_available():
        # 1) Direct launch with HCU warp_size=64 (4 warps -> block_x=256).
        direct_rec = make_record(entry, 4, 0, (256, 1, 1), (1, 1, 1), 1024, 0)
        installer(11, direct_rec)
        with tvm_ffi.use_raw_stream(tvm_ffi.device(f"cuda:{device_idx}"), 0xDEADBEEF):
            assert host(11) is True
        state = mock_lib.mock_hcu_state().contents
        assert state.launch_calls == 1, state.launch_calls
        assert tuple(state.last_grid) == (4, 1, 1), tuple(state.last_grid)
        assert tuple(state.last_block) == (256, 1, 1), tuple(state.last_block)
        assert state.last_shared == 1024, state.last_shared
        assert state.last_stream == 0xDEADBEEF, hex(state.last_stream)
        assert state.last_param_count == 4, state.last_param_count
        assert tuple(state.last_params[:4]) == (11, 100, 0, 0), tuple(
            state.last_params[:4]
        )

        # 2) Indexed slot-map launch reordering candidates (c200, m64).
        indexed_rec = make_record(
            entry, 6, -1, (128, 1, 1), (1, 1, 1), 512, 0, (2, 0), 3
        )
        installer(22, indexed_rec)
        assert host(22) is True
        state = mock_lib.mock_hcu_state().contents
        assert state.launch_calls == 2, state.launch_calls
        assert tuple(state.last_grid) == (6, 1, 1), tuple(state.last_grid)
        assert tuple(state.last_block) == (128, 1, 1), tuple(state.last_block)
        assert state.last_shared == 512, state.last_shared
        assert state.last_param_count == 4, state.last_param_count
        assert tuple(state.last_params[:4]) == (200, 22, 0, 0), tuple(
            state.last_params[:4]
        )

        # 3) Empty grid (gx = 0) must skip mgpuLaunchKernel cleanly.
        empty_rec = make_record(entry, 0, 0, (64, 1, 1), (1, 1, 1), 0, 0)
        installer(33, empty_rec)
        assert host(33) is True
        state = mock_lib.mock_hcu_state().contents
        assert state.launch_calls == 2, state.launch_calls

        # 4) Device mismatch must fail monadically (False) without launching.
        wrong_dev_entry = loader(payload_bytes, "mock_hcu_kernel", device_idx + 1, arch_id)
        wrong_dev_rec = make_record(
            wrong_dev_entry, 1, 0, (64, 1, 1), (1, 1, 1), 0, 0
        )
        installer(44, wrong_dev_rec)
        assert host(44) is False
        state = mock_lib.mock_hcu_state().contents
        assert state.launch_calls == 2, state.launch_calls
        del direct_rec, indexed_rec, empty_rec, wrong_dev_rec, wrong_dev_entry

    # 5) Teardown must invoke mgpuModuleUnload on every loaded handle.
    clearer()
    del entry, loader, installer, clearer, host, engine
    gc.collect()
    state = mock_lib.mock_hcu_state().contents
    expected_unloads = 3 if torch.cuda.is_available() else 2
    assert state.unload_calls == expected_unloads, (
        state.unload_calls,
        expected_unloads,
    )
    stats = tvm_ffi.get_global_func("trident.runtime.kernel_resource_stats")()
    assert stats["modules_loaded"] == expected_unloads, stats
    assert stats["modules_unloaded"] == expected_unloads, stats
"""

HCU_FULL_STACK_HARNESS = r"""
import ctypes
import gc
import importlib.metadata as im
import sys
from types import SimpleNamespace
from unittest import mock

import torch
import triton
import triton.language as tl
import tvm_ffi

import trident
from trident.guards.codes import tensor as tensor_guard_mod
from trident.utils import runtime as runtime_utils

mock_lib_path = sys.argv[1]


class MockState(ctypes.Structure):
    _fields_ = [
        ("load_calls", ctypes.c_int),
        ("get_fn_calls", ctypes.c_int),
        ("launch_calls", ctypes.c_int),
        ("unload_calls", ctypes.c_int),
        ("fail_load", ctypes.c_int),
        ("fail_get_fn", ctypes.c_int),
        ("last_binary_size", ctypes.c_size_t),
        ("last_binary", ctypes.c_char * 64),
        ("last_name", ctypes.c_char * 64),
        ("last_grid", ctypes.c_ssize_t * 3),
        ("last_block", ctypes.c_ssize_t * 3),
        ("last_shared", ctypes.c_int32),
        ("last_stream", ctypes.c_size_t),
        ("last_param_count", ctypes.c_size_t),
        ("last_params", ctypes.c_int64 * 8),
    ]


package_dir = (im.distribution("trident")._path.parent / "trident").resolve()
hcu_libs = [
    str(package_dir / "lib" / "libTridentFFI.so"),
    str(package_dir / "lib" / "libTridentAtenFFI.so"),
    mock_lib_path,
    str(torch._C.__file__),
    tvm_ffi.libinfo.find_libtvm_ffi(),
]

mock_lib = ctypes.CDLL(mock_lib_path)
mock_lib.mock_hcu_state.restype = ctypes.POINTER(MockState)


class DeterministicTuner(triton.runtime.Autotuner):
    def __init__(self, fn, configs):
        super().__init__(
            fn,
            fn.arg_names,
            configs,
            ["n"],
            reset_to_zero=None,
            restore_value=None,
            pre_hook=None,
            post_hook=None,
        )

    def run(self, *args, **kwargs):
        values = {**dict(zip(self.arg_names, args)), **kwargs}
        chosen = self.configs[0] if values["n"] <= 128 else self.configs[1]
        self.best_config = chosen
        return self.fn.run(*args, **kwargs, **chosen.all_kwargs())


@triton.jit
def add_one_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1.0, mask=mask)


tuned_add_one = DeterministicTuner(
    add_one_kernel,
    [
        triton.Config({"BLOCK": 64}, num_warps=2),
        triton.Config({"BLOCK": 256}, num_warps=4),
    ],
)


def run_add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    tuned_add_one[grid](x, out, n)
    return out


_orig_lookup = trident.triton_dispatch.lookup_compiled_kernel


def fake_hcu_lookup_compiled_kernel(*args, **kwargs):
    # Adapt compiled kernel metadata/asm to simulate FlagTree HCU hsaco + gfx928 + warp_size=64.
    kernel = _orig_lookup(*args, **kwargs)
    meta_fields = dict(kernel.metadata._asdict())
    meta_fields["warp_size"] = 64
    meta_fields["target"] = SimpleNamespace(
        backend="hip", arch="gfx928", warp_size=64
    )
    block_tag = f"{kernel.metadata.num_warps}w".encode("ascii")
    return SimpleNamespace(
        src=kernel.src,
        metadata=SimpleNamespace(**meta_fields),
        asm={"hsaco": b"\x7fELF_HCU_HSACO_" + block_tag},
    )


def physical_dlpack_device_type(device: torch.device) -> int:
    # Real input tensors on this test host carry the host GPU's DLPack tag.
    index = 0 if device.index is None else device.index
    return tvm_ffi.device(f"{device.type}:{index}").dlpack_device_type()


with (
    mock.patch.object(runtime_utils, "FLAGTREE_BACKEND", "hcu"),
    mock.patch.object(trident.backend, "find_runtime_libraries", return_value=hcu_libs),
    mock.patch.object(
        trident.triton_dispatch,
        "lookup_compiled_kernel",
        side_effect=fake_hcu_lookup_compiled_kernel,
    ),
    mock.patch.object(
        tensor_guard_mod,
        "dlpack_device_type_for_guard",
        side_effect=physical_dlpack_device_type,
    ),
):
    compiled = trident.jit(run_add_one)

    # 1) First call (n=64 -> BLOCK=64, num_warps=2, warp_size=64 -> block_x=128)
    x64 = torch.randn(64, device="cuda", dtype=torch.float32)
    compiled(x64)
    state = mock_lib.mock_hcu_state().contents
    assert state.load_calls == 1, state.load_calls
    assert state.last_binary == b"\x7fELF_HCU_HSACO_2w", state.last_binary

    # 2) Hot-path route hit on n=64 with a real non-default PyTorch stream
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        compiled(x64)
    state = mock_lib.mock_hcu_state().contents
    assert state.launch_calls == 1, state.launch_calls
    assert tuple(state.last_grid) == (1, 1, 1), tuple(state.last_grid)
    assert tuple(state.last_block) == (128, 1, 1), tuple(state.last_block)
    assert state.last_stream == stream.cuda_stream, (
        hex(state.last_stream),
        hex(stream.cuda_stream),
    )

    # 3) New shape (n=512 -> BLOCK=256, num_warps=4, warp_size=64 -> block_x=256)
    x512 = torch.randn(512, device="cuda", dtype=torch.float32)
    compiled(x512)  # dynamic route miss -> loads 2nd hsaco & installs route
    state = mock_lib.mock_hcu_state().contents
    assert state.load_calls == 2, state.load_calls
    assert state.last_binary == b"\x7fELF_HCU_HSACO_4w", state.last_binary

    # 4) Hot-path route hit on n=512 via native HCU mgpuLaunchKernel
    compiled(x512)
    state = mock_lib.mock_hcu_state().contents
    assert state.launch_calls == 2, state.launch_calls
    assert tuple(state.last_grid) == (2, 1, 1), tuple(state.last_grid)
    assert tuple(state.last_block) == (256, 1, 1), tuple(state.last_block)

    # 5) Specialization #2 (float16) triggers host recompilation + route replay
    x64_f16 = torch.randn(64, device="cuda", dtype=torch.float16)
    compiled(x64_f16)
    # Replayed float32 route on n=512 must still hit natively without reloading
    loads_before = mock_lib.mock_hcu_state().contents.load_calls
    compiled(x512)
    state = mock_lib.mock_hcu_state().contents
    assert state.load_calls == loads_before, (state.load_calls, loads_before)
    assert state.launch_calls == 3, state.launch_calls

    # 6) GC teardown must unload every loaded HCU module cleanly
    total_loaded = mock_lib.mock_hcu_state().contents.load_calls
    del compiled, x64, x512, x64_f16
    gc.collect()
    state = mock_lib.mock_hcu_state().contents
    assert state.unload_calls == total_loaded, (state.unload_calls, total_loaded)
    stats = tvm_ffi.get_global_func("trident.runtime.kernel_resource_stats")()
    assert stats["modules_loaded"] == total_loaded, stats
    assert stats["modules_unloaded"] == total_loaded, stats
"""


def _find_compiler(*candidates: str) -> str | None:
    for name in candidates:
        if not name:
            continue
        found = shutil.which(name)
        if found:
            return found
        if Path(name).is_file() and os.access(name, os.X_OK):
            return name
    return None


class MultiBackendTest(unittest.TestCase):
    def test_hcu_runtime_helpers_and_dispatch_policy(self) -> None:
        metadata = SimpleNamespace(
            target=SimpleNamespace(backend="hip", arch="gfx928", warp_size=64),
            name="linear_kernel",
        )
        kernel = SimpleNamespace(metadata=metadata, asm={"hsaco": b"\x7fELF"})
        with (
            mock.patch.object(runtime_utils, "FLAGTREE_BACKEND", "hcu"),
            new_context() as context,
            ir.Location.unknown(context),
        ):
            self.assertEqual(runtime_utils.target_backend(), "hip")
            self.assertFalse(runtime_utils.supports_cluster())
            self.assertFalse(runtime_utils.supports_set_default_device())

            binary, target = runtime_utils.kernel_binary(kernel)
            self.assertEqual(binary, b"\x7fELF")
            self.assertEqual(target.arch, "gfx928")
            arch_id = runtime_utils.kernel_arch_id(target.arch)
            self.assertIsInstance(arch_id, int)
            self.assertGreaterEqual(arch_id, 0)
            self.assertEqual(arch_id, runtime_utils.kernel_arch_id("gfx928"))
            self.assertEqual(runtime_utils.kernel_arch_id(90), 90)

            wrong_backend = SimpleNamespace(
                metadata=SimpleNamespace(target=SimpleNamespace(backend="cuda")),
                asm={"hsaco": b"\x7fELF"},
            )
            with self.assertRaisesRegex(ValueError, "Unsupported Triton target"):
                runtime_utils.kernel_binary(wrong_backend)

            bad_binary = SimpleNamespace(
                metadata=metadata,
                asm={"hsaco": "not-bytes"},
            )
            with self.assertRaisesRegex(TypeError, "expected hsaco to contain bytes"):
                runtime_utils.kernel_binary(bad_binary)

            module = ir.Module.create()
            runtime_utils.configure_gpu_runtime(module)
            attrs = module.operation.attributes
            self.assertEqual(str(attrs["trident.supports_cluster"]), "false")
            self.assertEqual(str(attrs["trident.supports_set_default_device"]), "false")

            spec = KernelLaunchSpec(
                specializations=(),
                binary=binary,
                arch=target.arch,
                kernel_name="linear_kernel",
                signature=(),
                constexprs=(),
                grid=(("const", 1), ("const", 1), ("const", 1)),
                block=(256, 1, 1),
                shared=0,
                backend="hip",
                warp_size=64,
            )
            self.assertTrue(supported_launch(spec))
            for overrides in (
                {"backend": "cuda"},
                {"cluster": (2, 1, 1), "num_ctas": 2},
                {"num_ctas": 2},
                {"requires_scratch": True},
                {"launch_cooperative_grid": True},
                {"launch_pdl": True},
            ):
                with self.subTest(overrides=overrides):
                    self.assertFalse(
                        supported_launch(
                            KernelLaunchSpec(**{**spec.__dict__, **overrides})
                        )
                    )

    def test_hcu_minimal_runtime_compile_and_execute(self) -> None:
        cc = _find_compiler(os.environ.get("CC", ""), "cc", "clang", "gcc")
        if cc is None:
            self.skipTest("no C compiler available to build mock HCU runtime")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "mock_hcu_runtime.c"
            lib = tmp / "libmock_hcu_runtime.so"
            src.write_text(MOCK_HCU_RUNTIME_C)
            subprocess.run(
                [cc, "-shared", "-fPIC", "-O2", str(src), "-o", str(lib)],
                check=True,
                capture_output=True,
                text=True,
            )

            result = subprocess.run(
                [sys.executable, "-c", HCU_SUBPROCESS_HARNESS, str(lib)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"isolated HCU ExecutionEngine test failed:\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )

    def test_ffi_runtime_has_no_cuda_dependency(self) -> None:
        runtime_cc = REPO_ROOT / "ffi" / "lib" / "Runtime.cc"
        ffi_cmake = REPO_ROOT / "ffi" / "lib" / "CMakeLists.txt"
        if runtime_cc.is_file() and ffi_cmake.is_file():
            runtime_src = runtime_cc.read_text()
            cmake_src = ffi_cmake.read_text()
            for forbidden in (
                r"#include\s*<cuda",
                r"libcuda\.so",
                r"\bcuInit\b",
                r"\bcuCtx",
                r"\bcuDevicePrimaryCtx",
                r"\bcuFuncSetAttribute\b",
            ):
                self.assertIsNone(
                    re.search(forbidden, runtime_src),
                    f"forbidden CUDA dependency {forbidden!r} found in Runtime.cc",
                )
            self.assertNotIn("CUDAToolkit", cmake_src)

        readelf = shutil.which("readelf")
        package_dir = (im.distribution("trident")._path.parent / "trident").resolve()
        ffi_lib = package_dir / "lib" / "libTridentFFI.so"
        if readelf and ffi_lib.is_file():
            out = subprocess.check_output([readelf, "-d", str(ffi_lib)], text=True)
            needed = [line for line in out.splitlines() if "(NEEDED)" in line]
            for line in needed:
                self.assertNotRegex(line, r"\[libcuda\.so|\[libcudart\.so")

    def test_hcu_runtime_source_compiles_without_cuda_and_exports_exact_abi(
        self,
    ) -> None:
        hcu_cc = REPO_ROOT / "core" / "lib" / "Runtime" / "hcu" / "HcuRuntime.cc"
        if not hcu_cc.is_file():
            self.skipTest("source tree HcuRuntime.cc not available")
        cxx = _find_compiler(os.environ.get("CXX", ""), "c++", "clang++", "g++")
        nm = shutil.which("nm")
        if cxx is None or nm is None:
            self.skipTest("no C++ compiler or nm available")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            poison = tmp / "poison_cuda"
            stub_hip = tmp / "stub_hip" / "hip"
            poison.mkdir(parents=True)
            stub_hip.mkdir(parents=True)
            for header in ("cuda.h", "cuda_runtime.h", "cuda_runtime_api.h"):
                (poison / header).write_text(
                    '#error "CUDA header must not be included in HcuRuntime.cc"\n'
                )
            (stub_hip / "hip_runtime.h").write_text(STUB_HIP_RUNTIME_H)

            obj = tmp / "HcuRuntime.o"
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-O2",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{poison}",
                    f"-I{tmp / 'stub_hip'}",
                    "-c",
                    str(hcu_cc),
                    "-o",
                    str(obj),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            symbols = subprocess.check_output(
                [nm, "-g", "--defined-only", str(obj)], text=True
            )
            exported = {
                line.split()[-1]
                for line in symbols.splitlines()
                if len(line.split()) >= 3
            }
            self.assertEqual(
                exported,
                {
                    "mgpuModuleLoad",
                    "mgpuModuleUnload",
                    "mgpuModuleGetFunction",
                    "mgpuLaunchKernel",
                },
            )

    def test_ffi_runtime_sources_compile_without_cuda_headers(self) -> None:
        ffi_dir = REPO_ROOT / "ffi"
        sources = (
            ffi_dir / "lib" / "Runtime.cc",
            ffi_dir / "lib" / "Exception.cc",
        )
        if not all(src.is_file() for src in sources):
            self.skipTest("source tree ffi/lib sources not available")
        cxx = _find_compiler(os.environ.get("CXX", ""), "c++", "clang++", "g++")
        if cxx is None:
            self.skipTest("no C++ compiler available")

        torch_include = Path(torch.__file__).resolve().parent / "include"
        python_include = sysconfig.get_path("include")
        if not torch_include.is_dir() or not python_include:
            self.skipTest("Torch or Python development headers not available")

        include_flags = [
            f"-I{ffi_dir / 'include'}",
            f"-I{ffi_dir / 'lib'}",
            "-isystem",
            str(tvm_ffi.libinfo.find_include_path()),
            "-isystem",
            str(tvm_ffi.libinfo.find_dlpack_include_path()),
            "-isystem",
            str(torch_include),
            "-isystem",
            str(torch_include / "torch" / "csrc" / "api" / "include"),
            "-isystem",
            str(python_include),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            poison = tmp / "poison_cuda"
            poison.mkdir(parents=True)
            for header in (
                "cuda.h",
                "cuda_runtime.h",
                "cuda_runtime_api.h",
                "nvrtc.h",
            ):
                (poison / header).write_text(
                    '#error "CUDA header must not be included in TridentFFI"\n'
                )

            for src in sources:
                with self.subTest(source=src.name):
                    obj = tmp / f"{src.stem}.o"
                    dep = tmp / f"{src.stem}.d"
                    subprocess.run(
                        [
                            cxx,
                            "-std=c++17",
                            "-O2",
                            "-fPIC",
                            f"-I{poison}",
                            *include_flags,
                            "-MD",
                            "-MF",
                            str(dep),
                            "-c",
                            str(src),
                            "-o",
                            str(obj),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    deps = dep.read_text().replace("\\\n", " ").split()
                    cuda_deps = [
                        d
                        for d in deps
                        if "/usr/local/cuda" in d
                        or Path(d).name
                        in (
                            "cuda.h",
                            "cuda_runtime.h",
                            "cuda_runtime_api.h",
                            "nvrtc.h",
                        )
                    ]
                    self.assertEqual(
                        cuda_deps,
                        [],
                        f"unexpected CUDA Toolkit header deps in {src.name}: {cuda_deps}",
                    )

    def test_full_trident_jit_pipeline_under_simulated_hcu(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest(
                "GPU required to compile Triton kernel in full-stack HCU test"
            )
        cc = _find_compiler(os.environ.get("CC", ""), "cc", "clang", "gcc")
        if cc is None:
            self.skipTest("no C compiler available to build mock HCU runtime")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "mock_hcu_runtime.c"
            lib = tmp / "libmock_hcu_runtime.so"
            src.write_text(MOCK_HCU_RUNTIME_C)
            subprocess.run(
                [cc, "-shared", "-fPIC", "-O2", str(src), "-o", str(lib)],
                check=True,
                capture_output=True,
                text=True,
            )

            harness = tmp / "hcu_full_stack_harness.py"
            harness.write_text(HCU_FULL_STACK_HARNESS)
            result = subprocess.run(
                [sys.executable, str(harness), str(lib)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"full-stack simulated HCU test failed:\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
