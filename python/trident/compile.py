# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast, overload

from .backend import TridentGraphModule
from .codegen import alloc_split_enabled, codegen_dump_dir, try_alloc_split_codegen
from .codegen.wrapper import bind_alloc_split_public, bind_no_alloc_split_dump

P = ParamSpec("P")
R = TypeVar("R")


def compile(fn: Callable[P, R]) -> Callable[P, R]:
    def f(*args: P.args, **kwargs: P.kwargs) -> R:
        gm: TridentGraphModule = TridentGraphModule(fn)
        gm.compile(*args, **kwargs)
        return cast(Callable[P, R], gm)

    return f


def _jit_impl(
    fn: Callable[P, R], *, dynamic: bool
) -> TridentGraphModule | Callable[P, R]:
    split = try_alloc_split_codegen(fn) if alloc_split_enabled() else None
    if split is not None:
        kernel = TridentGraphModule(split.kernel_fn, dynamic=dynamic)
        return bind_alloc_split_public(split, kernel)
    kernel = TridentGraphModule(fn, dynamic=dynamic)
    if codegen_dump_dir() is not None:
        return bind_no_alloc_split_dump(kernel, fn.__name__)
    return kernel


@overload
def jit(fn: Callable[P, R], *, dynamic: bool = True) -> TridentGraphModule: ...


@overload
def jit(
    fn: None = None, *, dynamic: bool = True
) -> Callable[[Callable[P, R]], TridentGraphModule]: ...


def jit(
    fn: Callable[P, R] | None = None, *, dynamic: bool = True
) -> (
    TridentGraphModule
    | Callable[[Callable[P, R]], TridentGraphModule | Callable[P, R]]
    | Callable[P, R]
):
    if fn is None:
        return lambda decorated_fn: _jit_impl(decorated_fn, dynamic=dynamic)
    return _jit_impl(fn, dynamic=dynamic)