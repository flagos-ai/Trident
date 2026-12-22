# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from trident.backend import TridentGraphModule
from trident.codegen.alloc_split import AllocSplitResult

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
        functools.update_wrapper(self, split.public_fn)
        self.fn = kernel.fn
        self.dynamic = kernel.dynamic

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self._public(*args, **kwargs)

    def compile(self, *args: Any, **kwargs: Any) -> Any:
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