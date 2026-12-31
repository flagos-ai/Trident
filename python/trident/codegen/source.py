# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Source transformations applied before Trident traces Python functions."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from types import FunctionType
from typing import Any


def _is_libentry_decorator(node: ast.expr) -> bool:
    """Match ``@libentry``, ``@module.libentry`` and their call forms."""
    target = node.func if isinstance(node, ast.Call) else node
    while isinstance(target, ast.Attribute):
        if target.attr == "libentry":
            return True
        target = target.value
    return isinstance(target, ast.Name) and target.id == "libentry"


def strip_libentry(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Rebuild a function without its FlagGems ``libentry`` decorator.

    This keeps the function body and other decorators in source form, while
    avoiding any dependency on FlagGems' runtime decorator implementation.
    Functions without inspectable module-level source are left untouched.
    """
    source_fn = inspect.unwrap(fn)
    if not inspect.isfunction(source_fn) or source_fn.__closure__:
        return fn
    try:
        source = textwrap.dedent(inspect.getsource(source_fn))
        module = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return fn

    function = next(
        (
            node
            for node in module.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ),
        None,
    )
    if function is None:
        return fn
    kept = [d for d in function.decorator_list if not _is_libentry_decorator(d)]
    if len(kept) == len(function.decorator_list):
        return fn
    function.decorator_list = kept

    ast.fix_missing_locations(module)
    namespace = dict(source_fn.__globals__)
    filename = inspect.getsourcefile(source_fn) or "<trident-codegen>"
    exec(compile(module, filename, "exec"), namespace)  # noqa: S102
    rebuilt = namespace[function.name]
    rebuilt.__defaults__ = source_fn.__defaults__
    rebuilt.__kwdefaults__ = source_fn.__kwdefaults__
    rebuilt.__annotations__ = dict(source_fn.__annotations__)
    rebuilt.__dict__.update(
        {
            key: value
            for key, value in source_fn.__dict__.items()
            if key != "__wrapped__"
        }
    )
    rebuilt.__name__ = source_fn.__name__
    rebuilt.__qualname__ = source_fn.__qualname__
    rebuilt.__module__ = source_fn.__module__
    rebuilt.__doc__ = source_fn.__doc__
    return rebuilt


def unwrap_libentry_kernel(obj: Any) -> Any:
    """Return the inner Triton ``JITFunction`` when ``obj`` is a FlagGems LibEntry."""
    jit_function = getattr(obj, "jit_function", None)
    if jit_function is None:
        return obj
    try:
        import triton
    except ImportError:
        return obj
    jit_type = triton.runtime.jit.JITFunction
    if isinstance(obj, jit_type):
        return obj
    current: Any = obj
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        if isinstance(current, jit_type):
            return current
        seen.add(id(current))
        current = getattr(current, "fn", None)
    if isinstance(jit_function, jit_type):
        return jit_function
    return jit_function


def bind_unwrapped_triton_kernels(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Rebind LibEntry-wrapped kernels in a private globals dict for Dynamo tracing.

    ``@trident.jit`` wraps the Python launcher, while FlagGems puts ``@libentry()``
    on the Triton kernels that launcher calls. Dynamo cannot trace ``LibEntry.run``.
    The original module globals stay unchanged so eager FlagGems paths keep libentry.
    """
    if not inspect.isfunction(fn):
        return fn
    updates: dict[str, Any] = {}
    for name in fn.__code__.co_names:
        if name not in fn.__globals__:
            continue
        original = fn.__globals__[name]
        unwrapped = unwrap_libentry_kernel(original)
        if unwrapped is not original:
            updates[name] = unwrapped
    if not updates:
        return fn
    rebuilt = FunctionType(
        fn.__code__,
        {**fn.__globals__, **updates},
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    rebuilt.__kwdefaults__ = fn.__kwdefaults__
    rebuilt.__annotations__ = dict(getattr(fn, "__annotations__", {}))
    rebuilt.__dict__.update(fn.__dict__)
    rebuilt.__module__ = fn.__module__
    rebuilt.__qualname__ = fn.__qualname__
    rebuilt.__doc__ = fn.__doc__
    return rebuilt
