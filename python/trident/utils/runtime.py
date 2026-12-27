# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

import importlib.metadata as im

import torch
import triton
import tvm_ffi

from trident.core import ir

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


def gpu_object(kernel) -> ir.Attribute:
    binary, target = kernel_binary(kernel)
    escaped = "".join(f"\\{byte:02X}" for byte in binary)
    return ir.Attribute.parse(
        f'#gpu.object<#nvvm.target<chip = "sm_{target.arch}">, "{escaped}">'
    )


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
    # Load the FFI runtime before its generated ATen wrappers.
    for filename, description in (
        ("libTridentFFI.so", "Trident FFI Exception"),
        ("libTridentAtenFFI.so", "Trident ATen FFI"),
        ("libmlir_cuda_runtime.so", "MLIR CUDA runtime"),
    ):
        library = package_dir / "lib" / filename
        assert library.is_file(), f"missing {description} library: {library}"
        libraries.append(f"{library}")
    return [
        *libraries,
        torch_library,
        tvm_ffi.libinfo.find_libtvm_ffi(),
    ]
