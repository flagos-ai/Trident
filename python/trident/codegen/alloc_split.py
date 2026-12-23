# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Split ``torch.empty`` into an eager public wrapper plus a Trident kernel.

Only **factory-style** ops split automatically: before ``torch.empty`` the
function may only log (``logger.debug``) and fill default ``dtype`` / ``device``
(and similar) when the argument is ``None``.  Anything else—metadata such as
``M`` / ``N``, ``contiguous``, ``assert``, etc.—keeps a single ``@trident.jit``
body so performance matches ``TRIDENT_ALLOC_SPLIT=0``.
"""

from __future__ import annotations

import ast
import copy
import inspect
import os
import sys
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

ALLOC_CALL_WHITELIST: Final[frozenset[tuple[tuple[str, ...], str]]] = frozenset(
    {
        (("torch",), "empty"),
        (("torch",), "empty_like"),
        (("torch",), "new_empty"),
    }
)

DEVICE_SCOPE_WHITELIST: Final[frozenset[tuple[tuple[str, ...], str]]] = frozenset(
    {
        (("torch_device_fn",), "device"),
    }
)

DEVICE_ARG_NAMES: Final[frozenset[str]] = frozenset({"device"})

# Prelude work that must run only in the eager public wrapper (not again in the kernel).
_FACTORY_DEFAULT_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "dtype",
        "device",
        "layout",
        "pin_memory",
        "memory_format",
        "out_dtype",
    }
)

PRELUDE_SKIP_METHODS: Final[frozenset[str]] = frozenset(
    {
        "contiguous",
        "clone",
        "copy_",
        "detach",
        "detach_",
        "numpy",
        "tolist",
    }
)


def alloc_split_enabled() -> bool:
    raw = os.environ.get("TRIDENT_ALLOC_SPLIT", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def codegen_dump_dir() -> Path | None:
    raw = os.environ.get("TRIDENT_CODEGEN_DUMP_DIR", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def _attr_chain(node: ast.AST) -> tuple[str, ...] | None:
    parts: list[str] = []
    current: ast.AST | None = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
        return tuple(reversed(parts))
    return None


def _call_whitelist_key(func: ast.AST) -> tuple[tuple[str, ...], str] | None:
    if isinstance(func, ast.Attribute):
        chain = _attr_chain(func)
        if chain is None:
            return None
        *module, name = chain
        return (tuple(module), name)
    if isinstance(func, ast.Name):
        return ((), func.id)
    return None


def _is_whitelisted_alloc(call: ast.Call) -> bool:
    key = _call_whitelist_key(call.func)
    return key is not None and key in ALLOC_CALL_WHITELIST


@dataclass(frozen=True)
class _AllocSite:
    out_name: str
    empty_call: ast.Call
    index: int


def _find_alloc_site(body: Sequence[ast.stmt]) -> _AllocSite | None:
    for index, statement in enumerate(body):
        if not isinstance(statement, ast.Assign):
            continue
        if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
            continue
        if not isinstance(statement.value, ast.Call):
            continue
        if not _is_whitelisted_alloc(statement.value):
            continue
        return _AllocSite(
            out_name=statement.targets[0].id,
            empty_call=copy.deepcopy(statement.value),
            index=index,
        )
    return None


class _NameUseCollector(ast.NodeVisitor):
    def __init__(self, skip: frozenset[str]) -> None:
        self.names: set[str] = set()
        self._skip = skip

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and node.id not in self._skip:
            self.names.add(node.id)


def _names_read_in_body(body: Sequence[ast.stmt], skip: frozenset[str]) -> set[str]:
    collector = _NameUseCollector(skip)
    for statement in body:
        collector.visit(statement)
    return collector.names


def _names_defined_by_stmt(stmt: ast.stmt) -> set[str]:
    names: set[str] = set()
    if isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Tuple):
                for element in target.elts:
                    if isinstance(element, ast.Name):
                        names.add(element.id)
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        names.add(stmt.target.id)
    elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        names.add(stmt.target.id)
    return names


def _call_method_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _prelude_stmt_for_kernel_body(
    stmt: ast.stmt,
    *,
    param_names: frozenset[str],
) -> bool:
    if isinstance(stmt, ast.Assert):
        return False
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "debug"
    ):
        return False
    if not isinstance(stmt, ast.Assign):
        return False
    defined = _names_defined_by_stmt(stmt)
    if not defined:
        return False
    if isinstance(stmt.value, ast.Call):
        method = _call_method_name(stmt.value)
        if method in PRELUDE_SKIP_METHODS:
            return False
    if defined <= param_names:
        return False
    return True


def _is_logger_debug_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "debug"
    )


def _is_allowed_factory_default_rhs(value: ast.expr) -> bool:
    if isinstance(value, ast.Call):
        key = _call_whitelist_key(value.func)
        return key in (
            (("torch",), "get_default_dtype"),
            (("torch",), "device"),
        )
    return isinstance(value, (ast.Name, ast.Attribute))


def _is_default_value_if(stmt: ast.If) -> bool:
    if stmt.orelse:
        return False
    if len(stmt.body) != 1 or not isinstance(stmt.body[0], ast.Assign):
        return False
    assign = stmt.body[0]
    if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
        return False
    name = assign.targets[0].id
    if name not in _FACTORY_DEFAULT_PARAMS:
        return False
    test = stmt.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    if not isinstance(test.left, ast.Name) or test.left.id != name:
        return False
    if not (
        len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    ):
        return False
    return _is_allowed_factory_default_rhs(assign.value)


def _prelude_allows_alloc_split(prelude: Sequence[ast.stmt]) -> bool:
    """Whether ``empty`` is preceded only by factory-style defaulting (zeros-like)."""
    for stmt in prelude:
        if _is_logger_debug_stmt(stmt):
            continue
        if isinstance(stmt, ast.If) and _is_default_value_if(stmt):
            continue
        return False
    return True


def _prelude_kernel_stmts(
    prelude: Sequence[ast.stmt],
    kernel_tail: Sequence[ast.stmt],
    *,
    param_names: frozenset[str],
    out_name: str,
) -> list[ast.stmt]:
    skip = frozenset({out_name}) | param_names
    selected: list[ast.stmt] = []
    for index in _selected_prelude_stmt_indices(prelude, kernel_tail, skip=skip):
        stmt = prelude[index]
        if _prelude_stmt_for_kernel_body(stmt, param_names=param_names):
            selected.append(copy.deepcopy(stmt))
    return selected


def _selected_prelude_stmt_indices(
    prelude: Sequence[ast.stmt],
    kernel_tail: Sequence[ast.stmt],
    *,
    skip: frozenset[str],
) -> list[int]:
    needed = _names_read_in_body(kernel_tail, skip)
    indices: list[int] = []
    for index in range(len(prelude) - 1, -1, -1):
        stmt = prelude[index]
        defined = _names_defined_by_stmt(stmt)
        if not (defined & needed):
            continue
        indices.append(index)
        needed = (needed - defined) | _names_read_in_body([stmt], skip)
    indices.reverse()
    return indices


class _DeviceScopeRewriter(ast.NodeTransformer):
    def __init__(self, out_name: str) -> None:
        self._out_name = out_name

    def visit_With(self, node: ast.With) -> ast.AST:
        self.generic_visit(node)
        for item in node.items:
            call = item.context_expr
            if not isinstance(call, ast.Call):
                continue
            key = _call_whitelist_key(call.func)
            if key is None or key not in DEVICE_SCOPE_WHITELIST:
                continue
            new_args: list[ast.expr] = []
            for argument in call.args:
                if isinstance(argument, ast.Name) and argument.id in DEVICE_ARG_NAMES:
                    new_args.append(self._out_device_expr())
                else:
                    new_args.append(argument)
            call.args = new_args
        return node

    def _out_device_expr(self) -> ast.Attribute:
        return ast.Attribute(
            value=ast.Name(id=self._out_name, ctx=ast.Load()),
            attr="device",
            ctx=ast.Load(),
        )


def _make_function_def(
    *,
    name: str,
    args: ast.arguments,
    body: list[ast.stmt],
    decorator_list: list[ast.expr] | None = None,
    returns: ast.expr | None = None,
    type_params: list[Any] | None = None,
) -> ast.FunctionDef:
    fields: dict[str, Any] = {
        "name": name,
        "args": args,
        "body": body,
        "decorator_list": decorator_list or [],
        "returns": returns,
    }
    if sys.version_info >= (3, 12):
        fields["type_params"] = type_params or []
    return ast.FunctionDef(**fields)


def _param_names(func_def: ast.FunctionDef) -> list[str]:
    args = func_def.args
    names: list[str] = []
    names.extend(arg.arg for arg in args.posonlyargs)
    names.extend(arg.arg for arg in args.args)
    names.extend(arg.arg for arg in args.kwonlyargs)
    return names


def _build_kernel_def(
    func_def: ast.FunctionDef,
    *,
    site: _AllocSite,
    kernel_name: str,
) -> ast.FunctionDef:
    prelude = func_def.body[: site.index]
    kernel_tail = copy.deepcopy(func_def.body[site.index + 1 :])
    param_names = frozenset(_param_names(func_def))
    kernel_prelude = _prelude_kernel_stmts(
        prelude,
        kernel_tail,
        param_names=param_names,
        out_name=site.out_name,
    )
    rewriter = _DeviceScopeRewriter(site.out_name)
    kernel_tail_body = rewriter.visit(  # type: ignore[union-attr]
        ast.Module(body=kernel_tail, type_ignores=[])
    ).body
    kernel_body = [*kernel_prelude, *kernel_tail_body]
    used = _names_read_in_body(kernel_body, frozenset({site.out_name}))
    ordered = [name for name in _param_names(func_def) if name in used]
    arg_names = [*ordered, site.out_name]
    return _make_function_def(
        name=kernel_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in arg_names],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
            vararg=None,
            kwarg=None,
        ),
        body=kernel_body,
    )


def _build_public_def(
    func_def: ast.FunctionDef,
    *,
    site: _AllocSite,
    kernel_name: str,
    kernel_arg_names: Sequence[str],
) -> ast.FunctionDef:
    prelude = copy.deepcopy(func_def.body[: site.index])
    empty_stmt = ast.Assign(
        targets=[ast.Name(id=site.out_name, ctx=ast.Store())],
        value=copy.deepcopy(site.empty_call),
    )
    call = ast.Call(
        func=ast.Name(id=kernel_name, ctx=ast.Load()),
        args=[ast.Name(id=name, ctx=ast.Load()) for name in kernel_arg_names],
        keywords=[],
    )
    return _make_function_def(
        name=func_def.name,
        args=copy.deepcopy(func_def.args),
        body=[*prelude, empty_stmt, ast.Return(value=call)],
        returns=func_def.returns,
        type_params=getattr(func_def, "type_params", None),
    )


def _compile_function(
    func_def: ast.FunctionDef,
    *,
    globals_: dict[str, Any],
) -> Callable[..., Any]:
    module = ast.Module(body=[func_def], type_ignores=[])
    ast.fix_missing_locations(module)
    code = compile(module, "<trident-codegen>", "exec")
    namespace: dict[str, Any] = dict(globals_)
    exec(code, namespace)  # noqa: S102
    return namespace[func_def.name]


@dataclass(frozen=True)
class AllocSplitResult:
    original_name: str
    public_name: str
    kernel_name: str
    public_fn: Callable[..., Any]
    kernel_fn: Callable[..., Any]
    public_source: str
    kernel_source: str

    def merged_dump_source(self) -> str:
        return self.kernel_source.rstrip() + "\n\n" + self.public_source


def try_alloc_split_codegen(fn: Callable[..., Any]) -> AllocSplitResult | None:
    try:
        raw_source = inspect.getsource(fn)
    except (OSError, TypeError):
        return None
    source = textwrap.dedent(raw_source)
    tree = ast.parse(source)
    func_def = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef)),
        None,
    )
    if func_def is None:
        return None
    site = _find_alloc_site(func_def.body)
    if site is None:
        return None
    prelude = func_def.body[: site.index]
    if not _prelude_allows_alloc_split(prelude):
        return None

    kernel_name = f"_trident_{func_def.name}"
    kernel_def = _build_kernel_def(func_def, site=site, kernel_name=kernel_name)
    kernel_arg_names = [arg.arg for arg in kernel_def.args.args]

    public_def = _build_public_def(
        func_def,
        site=site,
        kernel_name=kernel_name,
        kernel_arg_names=kernel_arg_names,
    )

    public_module = ast.Module(body=[public_def], type_ignores=[])
    kernel_module = ast.Module(body=[kernel_def], type_ignores=[])
    ast.fix_missing_locations(public_module)
    ast.fix_missing_locations(kernel_module)
    public_source = ast.unparse(public_module) + "\n"
    kernel_source = ast.unparse(kernel_module) + "\n"

    globals_ = dict(fn.__globals__)
    kernel_fn = _compile_function(kernel_def, globals_=globals_)
    globals_[kernel_name] = kernel_fn
    public_fn = _compile_function(public_def, globals_=globals_)

    return AllocSplitResult(
        original_name=func_def.name,
        public_name=func_def.name,
        kernel_name=kernel_name,
        public_fn=public_fn,
        kernel_fn=kernel_fn,
        public_source=public_source,
        kernel_source=kernel_source,
    )


ALLOC_SPLIT_NA_MARKER: Final[str] = "# TRIDENT_ALLOC_SPLIT N/A\n"


def dump_alloc_split_unavailable(op_name: str, root: Path | None = None) -> Path:
    dump_root = root or codegen_dump_dir()
    if dump_root is None:
        raise ValueError("TRIDENT_CODEGEN_DUMP_DIR is not set")
    dump_root.mkdir(parents=True, exist_ok=True)
    path = dump_root / f"{op_name}.py"
    path.write_text(ALLOC_SPLIT_NA_MARKER, encoding="utf-8")
    return path


def dump_alloc_split(result: AllocSplitResult, root: Path | None = None) -> Path:
    dump_root = root or codegen_dump_dir()
    if dump_root is None:
        raise ValueError("TRIDENT_CODEGEN_DUMP_DIR is not set")
    dump_root.mkdir(parents=True, exist_ok=True)
    path = dump_root / f"{result.original_name}.py"
    path.write_text(result.merged_dump_source(), encoding="utf-8")
    return path