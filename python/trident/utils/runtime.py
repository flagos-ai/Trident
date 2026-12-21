# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.metadata as im
from typing import Any

import torch
import tvm_ffi

try:
    from triton._flagtree_backend import FLAGTREE_BACKEND
except ImportError:
    FLAGTREE_BACKEND = ""


def device_string_for_c10(device: torch.device) -> str:
    """Build a ``c10::Device`` parse string aligned with Dynamo guard literals."""
    if device.index is None and device.type in {"cuda", "hip", "rocm"}:
        return device.type
    return f"{device}"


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
        return tvm_ffi.device(device_string_for_c10(device))
    return _torch_device_for_abi(device_string_for_c10(device))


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
