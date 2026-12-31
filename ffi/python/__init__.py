# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Trident FFI runtime — Exception types and FFI utilities."""

import ctypes
import os
import sys

# Preload libTridentFFI.so so that tvm_ffi can discover its registered types.
#
# The library is loaded from the ``lib`` directory that belongs to *this*
# package, by explicit path. ``tvm_ffi.libinfo.load_lib_ctypes`` is not used:
# it resolves libraries through the metadata of a distribution named by the
# caller, which would tie this module to a distribution called ``trident`` and
# could pick up the library of a different, independently installed copy.
from .. import _runtime_library_dir

if sys.platform.startswith("win32"):
    _ffi_library_names = ("TridentFFI.dll",)
elif sys.platform.startswith("darwin"):
    _ffi_library_names = ("libTridentFFI.dylib", "libTridentFFI.so")
else:
    _ffi_library_names = ("libTridentFFI.so",)

_ffi_library_dir = _runtime_library_dir()
_ffi_library = next(
    (
        _ffi_library_dir / name
        for name in _ffi_library_names
        if (_ffi_library_dir / name).is_file()
    ),
    None,
)
if _ffi_library is None:
    raise RuntimeError(
        f"missing Trident FFI library: expected one of {', '.join(_ffi_library_names)} in {_ffi_library_dir}"
    )
if sys.platform.startswith("win32"):
    os.add_dll_directory(str(_ffi_library_dir))
ctypes.CDLL(str(_ffi_library), ctypes.RTLD_GLOBAL)

# Import auto-generated FFI API bindings (produced by tvm-ffi-stubgen).
# ``_ffi_api.py`` is generated at build time from libTridentFFI.so and
# installed alongside this ``__init__.py``.
from ._ffi_api import Exception

__all__ = [
    "Exception",
]
