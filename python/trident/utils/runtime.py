# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.metadata as im
from typing import Any

import torch
import triton
import tvm_ffi

from trident.core import ir

try:
    from triton._flagtree_backend import FLAGTREE_BACKEND
except ImportError:
    FLAGTREE_BACKEND = ""

# One CUDA primary context per device is retained by owned runtime entries.
BACKEND = "cuda"
SUPPORTS_CLUSTER = True
SUPPORTS_SET_DEFAULT_DEVICE = True
DL_DEVICE_TYPE = 2  # kDLCUDA


def current_device() -> int:
    return triton.runtime.driver.active.get_current_device()


def kernel_binary(kernel):
    target = kernel.metadata.target
    if target.backend != BACKEND:
        raise ValueError(f"Unsupported Triton target: {target}")
    return bytes(kernel.asm["cubin"]), target


def configure_gpu_runtime(module: ir.Module) -> None:
    attrs = module.operation.attributes
    attrs["trident.cuda"] = ir.BoolAttr.get(BACKEND == "cuda")
    attrs["trident.supports_cluster"] = ir.BoolAttr.get(SUPPORTS_CLUSTER)
    attrs["trident.supports_set_default_device"] = ir.BoolAttr.get(
        SUPPORTS_SET_DEFAULT_DEVICE
    )
    attrs["trident.dl_device_type"] = ir.IntegerAttr.get(
        ir.IntegerType.get_signless(32), DL_DEVICE_TYPE
    )


def dlpack_device_type_for_guard(device: torch.device) -> int:
    """Map a PyTorch device tag from Dynamo guards to runtime DLPack device_type.

    FlagTree HCU uses HIP tensors exposed as ``torch.device('cuda')`` in user
    code and Dynamo, while TVM FFI preserves them as ``rocm`` in DLPack.
    """
    device_type = device.type
    if FLAGTREE_BACKEND == "hcu" and device_type == "cuda":
        device_type = "rocm"
    index = 0 if device.index is None else device.index
    return tvm_ffi.device(f"{device_type}:{index}").dlpack_device_type()


_torch_device_for_abi = None


def torch_device_for_abi(device: torch.device) -> Any:
    """Pack ``torch.device`` the same way guard constant_device lowering does."""
    global _torch_device_for_abi
    if _torch_device_for_abi is None:
        _torch_device_for_abi = tvm_ffi.get_global_func(
            "trident.runtime.torch_device_for_abi", allow_missing=True
        )
    if _torch_device_for_abi is None:
        return tvm_ffi.device(f"{device}")
    return _torch_device_for_abi(f"{device}")


def find_runtime_libraries() -> list[str]:
    """Find the Trident runtime libraries.

    Returns:
        Paths to the Trident runtime libraries

    Raises:
        RuntimeError: If any runtime library is not found
    """
    torch_library: str | None = torch._C.__file__
    assert torch_library is not None, "PyTorch C extension has no library path"
    package_dir = (im.distribution("trident")._path.parent / "trident").resolve()
    libraries: list[str] = []
    gpu_runtime = (
        ("libTridentHcuRuntime.so", "Trident Hcu runtime")
        if FLAGTREE_BACKEND == "hcu"
        else ("libmlir_cuda_runtime.so", "MLIR CUDA runtime")
    )
    # Load the FFI runtime before its generated ATen wrappers.
    for filename, description in (
        ("libTridentFFI.so", "Trident FFI Exception"),
        ("libTridentAtenFFI.so", "Trident ATen FFI"),
        gpu_runtime,
    ):
        library = package_dir / "lib" / filename
        assert library.is_file(), f"missing {description} library: {library}"
        libraries.append(f"{library}")
    return [
        *libraries,
        torch_library,
        tvm_ffi.libinfo.find_libtvm_ffi(),
    ]
