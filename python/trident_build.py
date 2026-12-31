# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Build hooks that let a host project build and package Trident.

The host project (FlagTree) does not copy Trident's Python sources. It links
this directory into its own ``flagtree.trident`` package and builds the native
part through Trident's regular CMake entry point, configured as a separate
project. This module tells the host project how to drive that build and where
the results go.

Only the Python standard library is used: the host runs this file with
``runpy`` before its own build system is fully set up.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

# Built artifacts of Trident, relative to the package root. ``core`` and ``ffi``
# hold generated Python modules and native extensions, ``lib`` the runtime
# shared libraries loaded at run time.
BUILD_ARTIFACT_DIRS = ("core", "ffi", "lib")

# Files of the native build that are of no use at run time: static libraries
# (the standalone wheel excludes "*.a" too), the object files MLIR's install
# rules leave next to them, and bytecode caches created while the build
# imports modules.
_EXCLUDED_ARTIFACT_PATTERNS = ("*.a", "*.o", "objects-*", "__pycache__")

# Default name of the Trident python package inside the host project.
HOST_PACKAGE_PREFIX = "flagtree.trident"
# Directory of the host's Python packages, relative to the host project root.
HOST_PYTHON_ROOT = "python"
# File in the host's CMake build directory holding the directory the host's
# build installed Trident's results to. The name is agreed with the host's
# CMake files.
INSTALL_DIR_FILE = "trident-install-dir.txt"


def _iter_python_packages(package_root: Path, prefix: str):
    """Yield ``(dotted_name, directory)`` for every directory that holds Python sources.

    The package root is a symbolic link in the host tree. Package discovery
    therefore walks the link target explicitly instead of relying on
    ``setuptools.find_packages``, which is unreliable across directory links.

    The build results (``core``, ``ffi``, ``lib``) are not source packages,
    even though they contain Python modules: an editable build links them
    into the package directory. They are added to the package by the
    packaging step, after the build.
    """
    yield prefix, package_root
    for root, dirs, _files in os.walk(package_root):
        # Skip bytecode caches and the build results. Removing a directory
        # from ``dirs`` also keeps the walk from descending into it.
        dirs[:] = sorted(
            d for d in dirs if d != "__pycache__" and d not in BUILD_ARTIFACT_DIRS
        )
        for name in dirs:
            directory = Path(root) / name
            relative = directory.relative_to(package_root)
            yield ".".join((prefix, *relative.parts)), directory


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path)


def _ignore_non_runtime_files(directory, entries):
    """``shutil.copytree`` filter dropping build leftovers at every directory level.

    A matched directory is skipped with all of its content.
    """
    import fnmatch

    return {
        entry
        for entry in entries
        for pattern in _EXCLUDED_ARTIFACT_PATTERNS
        if fnmatch.fnmatch(entry, pattern)
    }


def _remove_artifact_link(path: Path) -> None:
    """Remove a link to a build result.

    Only a link is removed. A real directory or file of that name is not
    created by the build: it may hold sources, so the build stops instead of
    deleting it.
    """
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        raise RuntimeError(
            f"{path} exists and is not a link to a build result. The Trident package needs this name for its "
            "build results; move or remove the existing entry."
        )


class TridentBuildConfig:
    """Describes how the host project builds and packages Trident."""

    def __init__(
        self,
        project_root,
        source_root,
        host_package_prefix: str = HOST_PACKAGE_PREFIX,
        host_python_root: str = HOST_PYTHON_ROOT,
        cmake_build_dir=None,
    ):
        self.project_root = Path(project_root).resolve()
        self.source_root = Path(source_root).resolve()
        self.host_package_prefix = host_package_prefix
        # Directory of the host's Python packages, relative to the project root.
        # The host maps its packages with this directory as the base.
        self.host_python_root = Path(host_python_root)
        # Build directory of the separate Trident CMake project, set by the host
        # (`set_cmake_build_dir`): only the host knows where it builds.
        self._cmake_build_dir = (
            Path(cmake_build_dir).resolve() if cmake_build_dir else None
        )

    # ------------------------------------------------------------------ layout
    @property
    def host_package_dir(self) -> Path:
        """Directory of ``<host_package_prefix>`` inside the host source tree."""
        return (
            self.project_root
            / self.host_python_root
            / Path(*self.host_package_prefix.split("."))
        )

    @property
    def host_link_path(self) -> Path:
        return self.host_package_dir

    @property
    def python_source_dir(self) -> Path:
        return self.source_root / "python" / "trident"

    def set_cmake_build_dir(self, cmake_build_dir) -> None:
        """Tell where the host's CMake build directory is.

        The host's CMake build of Trident writes the location of the build
        results into ``trident-install-dir.txt`` in that directory, which
        keeps the definition of the location in the host's CMake files.
        """
        self._cmake_build_dir = Path(cmake_build_dir).resolve()

    def install_dir(self, build_lib) -> Path:
        """Directory the native build installs ``core``, ``ffi`` and ``lib`` into.

        Read from the file the host's CMake build writes after installing
        Trident. This is the install tree of the separate Trident CMake
        project; it is copied into the package afterwards.
        """
        del build_lib  # the location does not depend on the wheel layout
        if self._cmake_build_dir is None:
            raise RuntimeError(
                "The build directory of the host's CMake build is not set. The host must call "
                "TridentBuildConfig.set_cmake_build_dir() before using the build tree."
            )
        location_file = self._cmake_build_dir / INSTALL_DIR_FILE
        if not location_file.is_file():
            raise RuntimeError(
                f"{location_file} does not exist. The host's CMake build did not run its Trident step, "
                "which writes the location of the build results there."
            )
        return Path(location_file.read_text().strip())

    # ------------------------------------------------------------------- links
    def ensure_host_link(self) -> None:
        """Point ``<host_package_prefix>`` in the host tree at the Python sources.

        The committed link targets the default checkout under ``third_party``.
        A different source directory (an override, or a checkout placed
        elsewhere) needs the link to follow it, otherwise the host would package
        the sources of another checkout than the one it builds.
        """
        link = self.host_link_path
        if link.is_symlink():
            if link.resolve() == self.python_source_dir:
                return
            link.unlink()
        elif link.exists():
            # Never replace a real directory: it is either a stale copy or the
            # host's own sources, and deleting it silently would lose work.
            raise RuntimeError(
                f"{link} exists and is not a symbolic link; remove it so it can be linked to {self.python_source_dir}"
            )
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(self.python_source_dir, link.parent), link)

    # ------------------------------------------------------------------ cmake
    def cmake_args(self, build_lib) -> list[str]:
        del build_lib
        return [
            "-DTRITON_BUILD_TRIDENT=ON",
            f"-DTRIDENT_SOURCE_DIR={self.source_root}",
            f"-DTRIDENT_PYTHON_PACKAGE_PREFIX={self.host_package_prefix}",
        ]

    # ------------------------------------------------------------ build tree
    @staticmethod
    def _is_editable_build() -> bool:
        """Whether the host is installed in editable ("develop") mode.

        An editable install imports the package from the sources, not from the
        build tree, so the native build results have to be reachable from the
        source directory.
        """
        import sys

        return "editable_wheel" in sys.argv

    def _link_artifacts_into_sources(self) -> None:
        """Make the native build results importable from the source directory.

        The package directory in the sources is a link to this checkout. The
        three artifact directories are linked next to the Python sources and
        point into the install tree, where the build puts them. Nothing is
        copied into the checkout and no source file is touched.
        """
        install_dir = self.install_dir(None)
        package_dir = self.python_source_dir
        for name in BUILD_ARTIFACT_DIRS:
            target = install_dir / name
            if not target.is_dir():
                raise RuntimeError(
                    f"Trident build results are incomplete: {name} not found in {install_dir}. "
                    "The Trident CMake build did not run or did not install its output."
                )
            link = package_dir / name
            if link.is_symlink() and link.resolve() == target.resolve():
                continue
            _remove_artifact_link(link)
            os.symlink(os.path.relpath(target, link.parent), link)

    def _remove_artifact_links_from_sources(self) -> None:
        """Drop the artifact links in the source package (see _link_artifacts_into_sources)."""
        package_dir = self.python_source_dir
        for name in BUILD_ARTIFACT_DIRS:
            link = package_dir / name
            if link.is_symlink():
                link.unlink()

    def prepare_build_tree(self, build_lib: str) -> None:
        """Drop everything a previous build put into the package for Trident.

        The directory is removed as a whole rather than directory by
        directory. The sources are copied file by file, which leaves files of
        a previous build in place when a source was removed or renamed, or
        when another checkout is built. Such a leftover would be shipped as
        part of a Trident it does not belong to.

        The links an editable build leaves in the source package are removed
        as well, for every kind of build: a wheel build copies the sources,
        and would otherwise copy the linked build results as if they were
        sources. An editable build puts them back once the build results are
        in place.
        """
        self.ensure_host_link()
        self._remove_artifact_links_from_sources()
        package_dir = Path(build_lib).joinpath(*self.host_package_prefix.split("."))
        _remove_path(package_dir)

    def finalize_build_tree(self, build_lib: str) -> None:
        """Add the native build results to the packaged ``<host_package_prefix>``."""
        package_dir = Path(build_lib).joinpath(*self.host_package_prefix.split("."))
        install_dir = self.install_dir(build_lib)
        missing = [
            name for name in BUILD_ARTIFACT_DIRS if not (install_dir / name).is_dir()
        ]
        if missing:
            raise RuntimeError(
                f"Trident build results are incomplete: {', '.join(missing)} not found in {install_dir}. "
                "The Trident CMake build did not run or did not install its output."
            )
        for name in BUILD_ARTIFACT_DIRS:
            shutil.copytree(
                install_dir / name, package_dir / name, ignore=_ignore_non_runtime_files
            )
        if self._is_editable_build():
            self._link_artifacts_into_sources()

    # --------------------------------------------------------------- packaging
    def packages(self) -> tuple[str, ...]:
        """Python packages holding Trident sources, as ``<host_package_prefix>.*``."""
        return tuple(
            name
            for name, _dir in _iter_python_packages(
                self.python_source_dir, self.host_package_prefix
            )
        )

    def package_dirs(self) -> tuple[tuple[str, str], ...]:
        """Map every source package to its directory, relative to the project root.

        setuptools resolves each package in its own directory, so a sub-package
        ``<prefix>.a.b`` maps to ``<link>/a/b``. Paths are relative to the
        project root, like the host's own mappings: although the host maps the
        package root (``""``) to its Python directory, the source manifest is
        written with the project root as the base.
        """
        relative_link = self.host_package_dir.relative_to(self.project_root)
        directories = []
        for name, directory in _iter_python_packages(
            self.python_source_dir, self.host_package_prefix
        ):
            suffix = directory.relative_to(self.python_source_dir)
            # normpath drops the trailing "/." of the package root.
            directories.append(
                (name, Path(os.path.normpath(relative_link / suffix)).as_posix())
            )
        return tuple(directories)

    def console_scripts(self) -> list[str]:
        return []


def create_build_config(project_root, source_root):
    return TridentBuildConfig(project_root, source_root)
