# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

from trident.backend import TridentGraphModule
from trident.codegen.alloc_split import (
    AllocSplitResult,
    codegen_dump_dir,
    dump_alloc_split,
)


class _ExecutorProxy:
    __slots__ = ("_kernel", "_maybe_dump", "_public")

    def __init__(
        self,
        kernel: TridentGraphModule,
        public: Callable[..., Any],
        maybe_dump: Callable[[], None],
    ) -> None:
        self._kernel = kernel
        self._public = public
        self._maybe_dump = maybe_dump

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._maybe_dump()
        kernel_exec = self._kernel.executor
        if kernel_exec is self._kernel.compile:
            return kernel_exec(*args, **kwargs)
        return self._public(*args, **kwargs)


def _attach_kernel_surface(
    public: Callable[..., Any],
    *,
    split: AllocSplitResult,
    kernel: TridentGraphModule,
    maybe_dump: Callable[[], None],
) -> Callable[..., Any]:
    public.kernel_source = split.kernel_source
    public.public_source = split.public_source
    public._trident_kernel = kernel
    public._trident_split = split
    public.dynamic = kernel.dynamic
    public.fn = kernel.fn
    public._sub_modules = kernel._sub_modules
    public._dispatcher = kernel._dispatcher
    public.ctx = kernel.ctx
    public.executor = _ExecutorProxy(kernel, public, maybe_dump)

    def compile(*args: Any, **kwargs: Any) -> Any:
        maybe_dump()
        return kernel.compile(*args, **kwargs)

    public.compile = compile
    return public


def bind_alloc_split_public(
    split: AllocSplitResult,
    kernel: TridentGraphModule,
) -> Callable[..., Any]:
    """Return the eager public callable with Trident kernel metadata attached."""
    split.public_fn.__globals__[split.kernel_name] = kernel
    public = split.public_fn
    dump_root = codegen_dump_dir()
    if dump_root is None:

        def maybe_dump() -> None:
            return

        return _attach_kernel_surface(
            public, split=split, kernel=kernel, maybe_dump=maybe_dump
        )

    dumped = False

    def maybe_dump() -> None:
        nonlocal dumped
        if dumped:
            return
        dump_alloc_split(split, dump_root)
        dumped = True

    @functools.wraps(public)
    def public_with_dump(*args: Any, **kwargs: Any) -> Any:
        maybe_dump()
        return public(*args, **kwargs)

    return _attach_kernel_surface(
        public_with_dump, split=split, kernel=kernel, maybe_dump=maybe_dump
    )