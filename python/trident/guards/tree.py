# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Persistent dispatcher nodes and their native short-circuit IR construction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Final

from typing_extensions import override

from trident.core import ir
from trident.core.dialects import cf, scf, tvm_ffi
from trident.utils.values import constant, native

from .codes import GuardCode
from .scope import Scope


def _runtime_type_targets(type_: ir.Type) -> tuple[ir.Type, ...]:
    """Return concrete runtime tags implementing one semantic input type."""
    if isinstance(type_, (tvm_ffi.api.AnyType, tvm_ffi.abi.AnyType)):
        return ()
    if isinstance(type_, tvm_ffi.api.StrType):
        return (
            tvm_ffi.abi.RawStrType.get(),
            tvm_ffi.abi.SmallStrType.get(),
            tvm_ffi.abi.StrType.get(),
        )
    if isinstance(type_, tvm_ffi.api.UnionType):
        return tuple(
            target for member in type_.types for target in _runtime_type_targets(member)
        )
    return (type_,)


class Node(ABC):
    """A persistent recipe for one dispatcher node."""

    @abstractmethod
    def build(self, scope: Scope, fallback_block: ir.Block) -> ir.Block:
        """Emit fresh IR and return this node's entry block."""


def _build_children(
    nodes: Sequence[Node],
    scope: Scope,
    fallback_block: ir.Block,
) -> ir.Block:
    for node in reversed(nodes):
        fallback_block = node.build(scope, fallback_block)
    return fallback_block


class ExecutionNode(Node):
    """Forward the original argument pack and return the execution result."""

    def __init__(self, graph_symbol: str) -> None:
        self.graph_symbol: Final[str] = graph_symbol

    @override
    def build(self, scope: Scope, fallback_block: ir.Block) -> ir.Block:
        entry: ir.Block = fallback_block.region.blocks.append()
        with ir.InsertionPoint(entry):
            success, payload = tvm_ffi.api.pack_call(
                ir.FlatSymbolRefAttr.get(self.graph_symbol),
                scope.value,
                results=[tvm_ffi.abi.BoolType.get(), tvm_ffi.api.AnyType.get()],
            )
            scf.yield_([success, payload])
        return entry


class GuardNode(Node):
    """Branch on one read-only check shared by an ordered subtree."""

    def __init__(self, code: GuardCode) -> None:
        self.children: list[Node] = []
        self.code: Final[GuardCode] = code

    @override
    def build(self, scope: Scope, fallback_block: ir.Block) -> ir.Block:
        blocks = fallback_block.region.blocks
        entry, matched, failed = blocks.append(), blocks.append(), blocks.append()
        with ir.InsertionPoint(entry):
            [result] = self.code.build_result(scope, ir.Context.current)
            success, payload = tvm_ffi.monad.unpack(result)
            cf.cond_br(success, [], [], matched, failed)
        with ir.InsertionPoint(failed):
            none = tvm_ffi.api.upcast(tvm_ffi.api.AnyType.get(), constant(None))
            scf.yield_([tvm_ffi.abi.to(success), none])
        passed: ir.Block = _build_children(self.children, scope, fallback_block)
        with ir.InsertionPoint(matched):
            predicate = tvm_ffi.api.downcast(tvm_ffi.abi.BoolType.get(), payload)
            cf.cond_br(native(predicate), [], [], passed, fallback_block)
        return entry


class SCMNode(Node):
    """Bind signature-ordered arguments for a shared candidate subtree."""

    def __init__(self, input_types: Mapping[str, ir.Type]) -> None:
        self.children: list[Node] = []
        self.input_types: Final[dict[str, ir.Type]] = dict(input_types)

    @override
    def build(self, scope: Scope, fallback_block: ir.Block) -> ir.Block:
        blocks = fallback_block.region.blocks
        entry: ir.Block = blocks.append()
        matched = entry
        packed_values: dict[str, tuple[ir.Value, ir.Type]] = {}
        for index, (name, type_) in enumerate(self.input_types.items()):
            with ir.InsertionPoint(matched):
                value = tvm_ffi.api.pack_get(scope.value, native(constant(index)))
            packed_values[name] = (value, type_)
            targets = _runtime_type_targets(type_)
            if not targets:
                continue
            next_check: ir.Block = blocks.append()
            for target_index, target in enumerate(targets):
                alternative = (
                    fallback_block
                    if target_index == len(targets) - 1
                    else blocks.append()
                )
                with ir.InsertionPoint(matched):
                    compatible = tvm_ffi.api.isa(value, ir.TypeAttr.get(target))
                    cf.cond_br(compatible, [], [], next_check, alternative)
                matched = alternative
            matched = next_check
        with ir.InsertionPoint(matched):
            scope = Scope(
                scope.value,
                {
                    name: Scope(tvm_ffi.api.downcast(type_, value))
                    for name, (value, type_) in packed_values.items()
                },
            )
        first: ir.Block = _build_children(self.children, scope, fallback_block)
        with ir.InsertionPoint(matched):
            cf.br([], first)
        return entry


class Root:
    """The dispatcher's single persistent description, in specialization order."""

    def __init__(self) -> None:
        self.children: list[SCMNode] = []

    def symbols(self) -> list[str]:
        """Return unique execution symbols in specialization order."""
        symbols: dict[str, None] = {}

        def visit(node: Node) -> None:
            if isinstance(node, ExecutionNode):
                symbols.setdefault(node.graph_symbol, None)
            elif isinstance(node, (SCMNode, GuardNode)):
                for child in node.children:
                    visit(child)

        for child in self.children:
            visit(child)
        return list(symbols)

    def add(
        self,
        guard_codes: Sequence[GuardCode],
        input_types: Mapping[str, ir.Type],
        graph_symbol: str,
    ) -> None:
        """Extend the trailing common prefix without changing execution order."""
        scm_node: SCMNode
        guard_node: GuardNode
        if self.children and tuple(self.children[-1].input_types.items()) == tuple(
            input_types.items()
        ):
            scm_node = self.children[-1]
        else:
            scm_node = SCMNode(input_types)
            self.children.append(scm_node)
        children: list[Node] = scm_node.children
        for code in guard_codes:
            # Searching earlier siblings could move this execution ahead of
            # intervening candidates. Only the trailing prefix is safe to share.
            if (
                children
                and isinstance(children[-1], GuardNode)
                and children[-1].code.key == code.key
            ):
                guard_node = children[-1]
            else:
                guard_node = GuardNode(code)
                children.append(guard_node)
            children = guard_node.children
        children.append(ExecutionNode(graph_symbol))

    def build(self, scope: Scope) -> Sequence[ir.Value]:
        """Build a fresh dispatch region without retaining SSA in the tree."""
        machine = scf.ExecuteRegionOp(
            [tvm_ffi.abi.BoolType.get(), tvm_ffi.api.AnyType.get()], no_inline=True
        )
        entry, miss = machine.region.blocks.append(), machine.region.blocks.append()
        with ir.InsertionPoint(miss):
            rejection = tvm_ffi.api.upcast(
                tvm_ffi.api.AnyType.get(), tvm_ffi.api.exception("GuardMiss")
            )
            scf.yield_([constant(True), rejection])
        first: ir.Block = _build_children(self.children, scope, miss)
        with ir.InsertionPoint(entry):
            cf.br([], first)
        return machine.results
