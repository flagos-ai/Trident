# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast, overload

from .backend import TridentGraphModule
from .codegen import alloc_split_enabled, codegen_dump_dir, try_alloc_split_codegen
from .codegen.source import bind_unwrapped_triton_kernels, strip_libentry
from .codegen.wrapper import bind_alloc_split_public, bind_no_alloc_split_dump

P = ParamSpec("P")
R = TypeVar("R")


def compile(fn: Callable[P, R]) -> Callable[P, R]:
    fn = cast(Callable[P, R], bind_unwrapped_triton_kernels(strip_libentry(fn)))

    def f(*args: P.args, **kwargs: P.kwargs) -> R:
        gm: TridentGraphModule = TridentGraphModule(fn)
        gm.compile(*args, **kwargs)
        return cast(Callable[P, R], gm)

    return f


@overload
def jit(
    fn: Callable[P, R], *, dynamic: bool = True
) -> TridentGraphModule | Callable[P, R]: ...


@overload
def jit(
    fn: None = None, *, dynamic: bool = True
) -> Callable[[Callable[P, R]], TridentGraphModule | Callable[P, R]]: ...


def jit(
    fn: Callable[P, R] | None = None, *, dynamic: bool = True
) -> (
    TridentGraphModule
    | Callable[[Callable[P, R]], TridentGraphModule | Callable[P, R]]
    | Callable[P, R]
):
    if fn is None:
        return lambda decorated_fn: jit(decorated_fn, dynamic=dynamic)

    fn = cast(Callable[P, R], strip_libentry(fn))
    split = try_alloc_split_codegen(fn) if alloc_split_enabled() else None
    if split is not None:
        kernel_fn = bind_unwrapped_triton_kernels(split.kernel_fn)
        kernel = TridentGraphModule(kernel_fn, dynamic=dynamic)
        return bind_alloc_split_public(split, kernel)
    fn = cast(Callable[P, R], bind_unwrapped_triton_kernels(fn))
    kernel = TridentGraphModule(fn, dynamic=dynamic)
    if codegen_dump_dir() is not None:
        return bind_no_alloc_split_dump(kernel, fn.__name__)
    return kernel
