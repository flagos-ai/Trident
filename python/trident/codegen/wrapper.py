# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import functools
from collections.abc import Callable
from types import FunctionType
from typing import Any

from trident.backend import TridentGraphModule
from trident.codegen.alloc_split import (
    AllocSplitResult,
    codegen_dump_dir,
    dump_alloc_split,
    dump_alloc_split_unavailable,
    dump_codegen_source,
)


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
    public._dispatch_sites = kernel._dispatch_sites
    public.ctx = kernel.ctx
    public.stub_compile = kernel.stub_compile
    public.executor = public
    kernel._attach_public_surface(public)
    compiled = FunctionType(
        split.public_fn.__code__,
        {**split.public_fn.__globals__, split.kernel_name: kernel.compile},
        argdefs=split.public_fn.__defaults__,
    )
    compiled.__kwdefaults__ = split.public_fn.__kwdefaults__

    def compile(*args: Any, **kwargs: Any) -> Any:
        maybe_dump()
        return compiled(*args, **kwargs)

    public.compile = compile
    return public


class _JitNoSplitDump:
    """Delegates to ``TridentGraphModule``; first call may dump codegen output."""

    def __init__(
        self,
        kernel: TridentGraphModule,
        op_name: str,
        dump_source: str | None = None,
    ) -> None:
        self._kernel = kernel
        self._op_name = op_name
        self._dump_source = dump_source
        self._dumped = False
        functools.update_wrapper(self, kernel.fn)
        self.fn = kernel.fn
        self.dynamic = kernel.dynamic

    def _maybe_dump(self) -> None:
        if self._dumped or codegen_dump_dir() is None:
            return
        if self._dump_source is None:
            dump_alloc_split_unavailable(self._op_name)
        else:
            dump_codegen_source(self._op_name, self._dump_source)
        self._dumped = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._maybe_dump()
        return self._kernel(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._kernel, name)


def bind_no_alloc_split_dump(
    kernel: TridentGraphModule,
    op_name: str,
    dump_source: str | None = None,
) -> Callable[..., Any]:
    if codegen_dump_dir() is None:
        return kernel
    return _JitNoSplitDump(kernel, op_name, dump_source)


def bind_alloc_split_public(
    split: AllocSplitResult,
    kernel: TridentGraphModule,
) -> Callable[..., Any]:
    """Return the eager public callable with Trident kernel metadata attached."""
    split.public_fn.__globals__[split.kernel_name] = kernel
    public = split.public_fn
    dump_root = codegen_dump_dir()

    def maybe_dump() -> None:
        nonlocal dump_root
        if dump_root is not None:
            dump_alloc_split(split, dump_root)
            dump_root = None

    if dump_root is not None:

        @functools.wraps(split.public_fn)
        def public(*args: Any, **kwargs: Any) -> Any:
            maybe_dump()
            return split.public_fn(*args, **kwargs)

    return _attach_kernel_surface(
        public, split=split, kernel=kernel, maybe_dump=maybe_dump
    )
