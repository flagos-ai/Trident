# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ast
from collections.abc import Hashable
from typing import Final

from typing_extensions import Self, override

from trident.core import ir
from trident.core.dialects import tvm_ffi
from trident.utils.guards import input_path
from trident.utils.monad import BindScope

from ..expressions.lowering import ExpressionContext
from ..expressions.nodes import Expression, UnsupportedExpression
from ..expressions.syntax import parse_expression
from ..scope import Scope
from .base import GuardCode


def _is_input_length(expression: ast.expr) -> bool:
    """Return whether an expression reads the length of a dispatcher input."""
    if not (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id == "len"
        and len(expression.args) == 1
        and not expression.keywords
    ):
        return False
    [operand] = expression.args
    if input_path(operand) is not None:
        return True
    return (
        isinstance(operand, ast.Attribute)
        and operand.attr == "shape"
        and input_path(operand.value) is not None
    )


class ASTCode(GuardCode):
    def __init__(
        self,
        text: str,
        expression: ast.expr,
        *,
        source: ast.Subscript | None = None,
    ) -> None:
        super().__init__(text, source)
        self.expression: Final[Expression] = parse_expression(expression)
        self._expression_key: Final[str] = ast.dump(
            expression, include_attributes=False
        )
        # Preserve early constant checks independently of the Dynamo category.
        self.priority = 2
        if isinstance(expression, ast.Compare) and len(expression.ops) == 1:
            [operation], [comparator] = expression.ops, expression.comparators
            path = input_path(expression.left)
            if _is_input_length(expression.left):
                # Bounds checks must precede guards such as L["shape"][0].
                self.priority = 1
            elif (
                path is not None
                and len(path) == 1
                and (
                    isinstance(operation, ast.Eq)
                    and input_path(comparator) is None
                    or isinstance(operation, ast.Is)
                    and isinstance(comparator, ast.Constant)
                    and comparator.value is None
                )
            ):
                self.priority = 1

    @override
    def build_result(self, scope: Scope, context: ir.Context) -> list[ir.Value]:
        expression_context = ExpressionContext(self.text, scope, context)
        result = self.expression.build(expression_context)
        type_ = tvm_ffi.monad.ResultType.get(tvm_ffi.abi.BoolType.get())
        with (
            expression_context.local_scope(),
            BindScope([type_], [result]) as bind_scope,
        ):
            [value] = bind_scope.arguments
            bind_scope.yield_([expression_context.truth(value)])
        return bind_scope.results

    @property
    @override
    def key(self) -> Hashable:
        return ("ast", self._expression_key)

    @classmethod
    @override
    def parse(
        cls,
        text: str,
        source: ast.Subscript | None,
    ) -> Self | None:
        try:
            expression = ast.parse(text.strip(), mode="eval").body
            return cls(text, expression, source=source)
        except (SyntaxError, UnsupportedExpression):
            return None
