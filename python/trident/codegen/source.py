# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Source transformations applied before Trident traces Python functions."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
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
