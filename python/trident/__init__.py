# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pkgutil
from pathlib import Path

# The Python sources and the built artifacts (``core``, ``ffi``, ``lib``) may
# live in different directories: an editable checkout provides the ``.py``
# files while the native build is installed into the site-packages tree under
# the same package name. Merge every directory registered for this package so
# that both halves resolve, whichever name the package is installed under.
__path__ = pkgutil.extend_path(__path__, __name__)


def _check_requirements() -> None:
    """Fail with a message naming the missing package instead of a bare import error.

    Trident may be installed as part of another package (FlagTree installs it
    as ``flagtree.trident``) whose metadata does not list Trident's own
    requirements, so they cannot be assumed to be present.
    """
    import importlib.util

    # Python name -> name of the package to install
    requirements = {
        "torch": "torch",
        "tvm_ffi": "apache-tvm-ffi",
        "typing_extensions": "typing-extensions",
    }
    missing = [
        package
        for module, package in requirements.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise ModuleNotFoundError(
            f"Trident requires {' and '.join(missing)}, which {'is' if len(missing) == 1 else 'are'} not installed. "
            f"Install {'it' if len(missing) == 1 else 'them'} with: pip install {' '.join(missing)}"
        )


_check_requirements()


def _runtime_search_paths() -> list[Path]:
    """Directories that may hold the built Trident artifacts (``core``, ``ffi``, ``lib``)."""
    return [Path(path) for path in __path__]


def _runtime_library_dir() -> Path:
    """Directory holding the Trident runtime libraries (``libTridentFFI.so`` ...).

    A directory that is part of an install comes before one that is a link:
    when Trident is built as part of another package, an editable build of
    that package links the build results into this source directory. Those
    links serve that package's editable install only. An independently
    installed Trident, which shares this source directory, must keep using the
    libraries of its own install, which also stay valid when the other
    package's build tree is removed.

    Raises:
        RuntimeError: If no directory of this package contains a ``lib`` folder.
    """
    candidates = [path / "lib" for path in _runtime_search_paths()]
    for linked in (False, True):
        for library_dir in candidates:
            if library_dir.is_dir() and library_dir.is_symlink() == linked:
                return library_dir.resolve()
    raise RuntimeError(
        "Trident runtime libraries were not found: no directory of the Trident package contains a "
        f"'lib' folder (searched: {', '.join(str(path) for path in _runtime_search_paths())}). "
        "The native part of Trident is not built or not installed for this package."
    )


from .compile import compile, jit

__all__ = [
    "compile",
    "jit",
]
