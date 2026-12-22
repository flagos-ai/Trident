# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from trident.backend import TridentGraphModule
from trident.codegen.alloc_split import (
    AllocSplitResult,
    codegen_dump_dir,
    dump_alloc_split,
)

P = ParamSpec("P")
R = TypeVar("R")


class AllocSplitJitModule:
    """Public eager wrapper around a compiled Trident kernel."""

    def __init__(
        self,
        split: AllocSplitResult,
        kernel: TridentGraphModule,
    ) -> None:
        self._split = split
        self._kernel = kernel
        self.kernel_source = split.kernel_source
        self.public_source = split.public_source
        self._public = split.public_fn
        self._codegen_dumped = False
        functools.update_wrapper(self, split.public_fn)
        self.fn = kernel.fn
        self.dynamic = kernel.dynamic

    def _maybe_dump_codegen(self) -> None:
        if self._codegen_dumped:
            return
        dump_root = codegen_dump_dir()
        if dump_root is None:
            return
        dump_alloc_split(self._split, dump_root)
        self._codegen_dumped = True

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        self._maybe_dump_codegen()
        return self._public(*args, **kwargs)

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        self._maybe_dump_codegen()
        return self._kernel.compile(*args, **kwargs)

    @property
    def executor(self) -> Callable[..., Any]:
        kernel_exec = self._kernel.executor
        if kernel_exec is self._kernel.compile:
            return kernel_exec

        def run(*args: Any, **kwargs: Any) -> Any:
            return self._public(*args, **kwargs)

        return run

    def __getattr__(self, name: str) -> Any:
        return getattr(self._kernel, name)