# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Result builders and lexical scopes for monadic IR construction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import ExitStack
from types import TracebackType
from typing import TypeVar

from typing_extensions import Self, override

from trident.core import ir
from trident.core.dialects import scf, tvm_ffi


def if_with_else(
    condition: ir.Value, result_types: Sequence[ir.Type]
) -> scf.IfOp:
    """Create an SCF if with an else block across MLIR Python API versions."""
    operation = scf.IfOp(condition, result_types)
    operation.regions[1].blocks.append()
    return operation


class Scope(ABC):
    """Construct one block with an explicit, operation-specific terminator."""

    def __init__(self, block: ir.Block) -> None:
        self.block: ir.Block = block
        self._insertion_point: ir.InsertionPoint = ir.InsertionPoint(block)

    def __enter__(self) -> Self:
        self._insertion_point.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._insertion_point.__exit__(exc_type, exc_value, traceback)

    @property
    @abstractmethod
    def results(self) -> list[ir.Value]:
        """Complete operation results forwarded to the enclosing scope."""

    @abstractmethod
    def yield_(self, values: Sequence[ir.Value]) -> None:
        """Terminate only this block; operation results belong to its owner."""


class BindScope(Scope):
    """Expose borrowed payloads in one monadic success region."""

    def __init__(
        self, result_types: Sequence[ir.Type], inputs: Sequence[ir.Value]
    ) -> None:
        assert all(
            isinstance(type_, tvm_ffi.monad.ResultType) for type_ in result_types
        )
        assert all(
            isinstance(value.type, tvm_ffi.monad.ResultType) for value in inputs
        ), "bind inputs must be Results"
        self.operation: tvm_ffi.monad.BindOp = tvm_ffi.monad.BindOp(
            result_types, inputs
        )
        super().__init__(self.operation.add_entry_block())

    @property
    def arguments(self) -> Sequence[ir.Value]:
        return self.operation.arguments

    @property
    @override
    def results(self) -> list[ir.Value]:
        return [*self.operation.outputs]

    @override
    def yield_(self, values: Sequence[ir.Value]) -> None:
        with ir.InsertionPoint(self.block):
            tvm_ffi.monad.yield_(values)


_ScopeT = TypeVar("_ScopeT", bound=Scope)


class ScopeStack(ExitStack):
    """Enter local scopes and explicitly terminate them from innermost outward."""

    def __init__(self) -> None:
        super().__init__()
        self._scopes: list[Scope] = []

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self._scopes.clear()

    def bind(
        self, result_types: Sequence[ir.Type], inputs: Sequence[ir.Value]
    ) -> Sequence[ir.Value]:
        return self.enter_scope(BindScope(result_types, inputs)).arguments

    def enter_scope(self, scope: _ScopeT) -> _ScopeT:
        """Enter a scope and retain it for ordered Result forwarding."""
        self.enter_context(scope)
        self._scopes.append(scope)
        return scope

    def yield_(self, values: Sequence[ir.Value]) -> list[ir.Value]:
        """Drain this stack, forwarding complete results from each scope."""
        results: list[ir.Value] = [*values]
        while self._scopes:
            scope = self._scopes.pop()
            scope.yield_(results)
            results = scope.results
        self.close()
        return results


def checked_call(
    name: str, arguments: Sequence[ir.Value], result: ir.Type
) -> list[ir.Value]:
    """Return an asserting invocation wrapped as a successful Result."""
    call = tvm_ffi.api.GlobalCallOp(result, name, arguments)
    return [pure(call.result)]


def pure(value: ir.Value, *, result_type: ir.Type | None = None) -> ir.Value:
    """Wrap one borrowed payload in a successful Result."""
    assert isinstance(value, ir.Value), "pure requires one MLIR value"
    if result_type is None:
        result_type = tvm_ffi.monad.ResultType.get(value.type)
    assert isinstance(result_type, tvm_ffi.monad.ResultType)
    target = result_type.payload_type
    assert value.type == target or isinstance(
        target, (tvm_ffi.api.AnyType, tvm_ffi.api.UnionType)
    ), "payload type must match Result type"
    payload = tvm_ffi.api.upcast(target, value)
    return tvm_ffi.monad.PureOp(result_type, payload).output
