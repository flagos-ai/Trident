# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast, overload

from .backend import TridentGraphModule
from .codegen import (
    alloc_split_enabled,
    codegen_dump_dir,
    dump_alloc_split,
    try_alloc_split_codegen,
)
from .codegen.wrapper import AllocSplitJitModule

P = ParamSpec("P")
R = TypeVar("R")


def compile(fn: Callable[P, R]) -> Callable[P, R]:
    def f(*args: P.args, **kwargs: P.kwargs) -> R:
        gm: TridentGraphModule = TridentGraphModule(fn)
        gm.compile(*args, **kwargs)
        return cast(Callable[P, R], gm)

    return f


def _jit_impl(fn: Callable[P, R], *, dynamic: bool) -> TridentGraphModule | AllocSplitJitModule:
    if alloc_split_enabled():
        split = try_alloc_split_codegen(fn)
        if split is not None:
            dump_root = codegen_dump_dir()
            if dump_root is not None:
                dump_alloc_split(split, dump_root)
            kernel = TridentGraphModule(split.kernel_fn, dynamic=dynamic)
            split.public_fn.__globals__[split.kernel_name] = kernel
            return AllocSplitJitModule(split, kernel)
    return TridentGraphModule(fn, dynamic=dynamic)


@overload
def jit(fn: Callable[P, R], *, dynamic: bool = True) -> TridentGraphModule: ...


@overload
def jit(
    fn: None = None, *, dynamic: bool = True
) -> Callable[[Callable[P, R]], TridentGraphModule]: ...


def jit(
    fn: Callable[P, R] | None = None, *, dynamic: bool = True
) -> TridentGraphModule | Callable[[Callable[P, R]], TridentGraphModule] | AllocSplitJitModule:
    if fn is None:
        return lambda decorated_fn: _jit_impl(decorated_fn, dynamic=dynamic)
    return _jit_impl(fn, dynamic=dynamic)