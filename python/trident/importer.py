# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Import FX graphs and compiled Triton kernels into semantic MLIR.

All stored frontend values use TVM FFI types, including symbolic scalars.
ATen call order, tensor aliases, and mutations are preserved.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from functools import cached_property, reduce
from typing import Any, TypeAlias, cast

import sympy
import torch
import triton
import tvm_ffi as runtime
from torch.export.graph_signature import (
    ConstantArgument,
    InputKind,
    OutputKind,
)
from torch.utils import _pytree as pytree

from trident.core import ir
from trident.core.dialects import arith, cf, gpu, scf, tvm_ffi
from trident.utils.containers import container_read
from trident.utils.monad import BindScope, ScopeStack, checked_call, pure
from trident.utils.scf import if_op
from trident.utils.types import array_type, value_type
from trident.utils.values import (
    arithmetic,
    constant,
    native,
)

from .guards.codes.ast import ASTCode
from .guards.scope import Scope

from trident.utils.runtime import FLAGTREE_BACKEND

ImportedValue: TypeAlias = (
    ir.Value
    | tuple["ImportedValue", ...]
    | list["ImportedValue"]
    | dict[str, "ImportedValue"]
    | torch.fx.GraphModule
    | None
)


def _constant_value_attribute(value: Any, name: str) -> ir.Attribute:
    if isinstance(value, tuple):
        return ir.ArrayAttr.get(
            [
                _constant_value_attribute(element, f"{name}[{index}]")
                for index, element in enumerate(value)
            ]
        )
    elif isinstance(value, bool):
        return ir.BoolAttr.get(value)
    elif isinstance(value, int):
        assert -(1 << 63) <= value < (1 << 63), (
            f"constexpr specialization {name!r} does not fit in i64: {value}"
        )
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)
    elif isinstance(value, float):
        return ir.FloatAttr.get_f64(value)
    elif isinstance(value, str):
        return ir.StringAttr.get(value)
    else:
        raise NotImplementedError(
            f"unsupported constexpr specialization {name!r}: {value!r}"
        )


def _config_kwargs(config: Any) -> dict[str, Any]:
    return {str(key): value for key, value in config.all_kwargs().items()}


_GUARD_BINOPS: dict[Any, str] = {
    operator.add: "+",
    operator.sub: "-",
    operator.mul: "*",
    operator.floordiv: "//",
    operator.mod: "%",
    operator.truediv: "/",
}


def _format_dispatcher_source(path: Sequence[int | str]) -> str:
    source = "L"
    for key in path:
        source += f"[{key!r}]"
    return source


def _fx_guard_source(
    value: Any,
    input_paths: Mapping[str, Sequence[int | str]],
) -> str | None:
    """Rebuild a dispatcher guard expression from an FX kernel argument."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if not isinstance(value, torch.fx.Node):
        return None
    if value.op == "placeholder":
        path = input_paths.get(value.name)
        if path is None and isinstance(value.target, str):
            path = input_paths.get(value.target)
        return None if path is None else _format_dispatcher_source(path)
    if value.op != "call_function":
        return None
    target = value.target
    if target in _GUARD_BINOPS and len(value.args) >= 2:
        left = _fx_guard_source(value.args[0], input_paths)
        right = _fx_guard_source(value.args[1], input_paths)
        if left is None or right is None:
            return None
        return f"({left} {_GUARD_BINOPS[target]} {right})"
    if isinstance(target, torch._ops.OpOverload):
        name = target._schema.name.removeprefix("aten::")
        if name in {"sym_size", "sym_stride", "sym_storage_offset"} and value.args:
            tensor, *indices = value.args
            if name == "sym_storage_offset":
                tensor_source = _fx_guard_source(tensor, input_paths)
                return (
                    None
                    if tensor_source is None
                    else f"{tensor_source}.storage_offset()"
                )
            if len(indices) != 1 or not isinstance(indices[0], int):
                return None
            dimension = indices[0]
            if (
                name == "sym_size"
                and isinstance(tensor, torch.fx.Node)
                and tensor.op == "call_function"
                and isinstance(tensor.target, torch._ops.OpOverload)
                and tensor.target._schema.name.removeprefix("aten::") == "view"
                and len(tensor.args) >= 2
                and isinstance(tensor.args[1], (list, tuple))
                and 0 <= dimension < len(tensor.args[1])
            ):
                return _fx_guard_source(tensor.args[1][dimension], input_paths)
            tensor_source = _fx_guard_source(tensor, input_paths)
            if tensor_source is None:
                return None
            method = "size" if name == "sym_size" else "stride"
            return f"{tensor_source}.{method}()[{dimension}]"
    return None


def _specialization_guard(text: str) -> ASTCode:
    code = ASTCode.parse(text, None)
    assert code is not None, f"unsupported kernel specialization guard: {text!r}"
    return code


def _match_config_index(
    configs: Sequence[Any], best_config: Any
) -> int | None:
    best = _config_kwargs(best_config)
    for index, config in enumerate(configs):
        if _config_kwargs(config) == best:
            return index
    return None


def _cdiv_operands(dimension: Any) -> tuple[Any, int] | None:
    """Return ``(extent, divisor)`` for a Dynamo ``cdiv`` grid dimension."""
    if not isinstance(dimension, torch.fx.Node):
        return None
    if dimension.op != "call_function" or dimension.target is not operator.floordiv:
        return None
    left, divisor = dimension.args
    if not isinstance(divisor, int) or not isinstance(left, torch.fx.Node):
        return None
    if left.op != "call_function" or left.target is not operator.sub:
        return None
    add_node, one = left.args
    if one != 1 or not isinstance(add_node, torch.fx.Node):
        return None
    if add_node.op != "call_function" or add_node.target is not operator.add:
        return None
    extent, add_divisor = add_node.args
    if add_divisor != divisor:
        return None
    return extent, divisor


def _meta_key_for_grid_divisor(
    configs: Sequence[Any],
    grids: Sequence[Any],
    dimension_index: int,
    divisor: int,
) -> str | None:
    if not configs or not grids:
        return None
    keys = [
        str(key)
        for key, value in configs[0].kwargs.items()
        if value == divisor
    ]
    for key in keys:
        matched = True
        for config, grid in zip(configs, grids, strict=False):
            operands = _cdiv_operands(grid[dimension_index])
            config_kwargs = {str(k): v for k, v in config.kwargs.items()}
            if operands is None or operands[1] != config_kwargs.get(key):
                matched = False
                break
        if matched:
            return key
    return None


def _container_get(
    container: ir.Value, index: int | ir.Value, target: ir.Type
) -> list[ir.Value]:
    if isinstance(container.type, (tvm_ffi.api.TupleType, tvm_ffi.api.ArrayType)):
        return [pure(container_read(container, index, target))]
    else:
        return checked_call(
            "ffi.ArrayGetItem",
            [container, constant(index) if isinstance(index, int) else index],
            target,
        )


def _make_result_types(payload_types: Iterable[ir.Type]) -> list[ir.Type]:
    """Wrap TVM FFI payload types, using None for an empty sequence."""
    return [tvm_ffi.monad.ResultType.get(type_) for type_ in payload_types] or [
        tvm_ffi.monad.ResultType.get(tvm_ffi.abi.NoneType.get())
    ]


def _power(base: ir.Value, exponent: int) -> ir.Value:
    """Build a nonnegative constant power using the runtime's scalar widths."""
    assert isinstance(exponent, int) and exponent >= 0
    floating = isinstance(base.type, tvm_ffi.abi.FloatType)
    result = constant(1.0 if floating else 1)
    if floating:
        # Preserve sequential floating-point multiplication and rounding.
        for _ in range(exponent):
            result = tvm_ffi.arith.mul(result, base)
    else:
        # Squaring keeps the number of generated integer operations logarithmic.
        while exponent:
            if exponent & 1:
                result = tvm_ffi.arith.mul(result, base)
            exponent >>= 1
            if exponent:
                base = tvm_ffi.arith.mul(base, base)
    return result


def _resolve_triton_binder_value(
    name: str,
    value: Any,
) -> Any:
    if isinstance(value, torch.fx.Node):
        assert "val" in value.meta, (
            f"Triton binder argument {name} node {value.name} "
            "does not contain metadata value"
        )
        return (
            triton.MockTensor(dtype=metadata_value.dtype)
            if isinstance(metadata_value := value.meta["val"], torch.Tensor)
            else _resolve_triton_binder_value(name, metadata_value)
        )
    elif isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return _resolve_triton_binder_value(name, value.node.hint)
    elif isinstance(value, tuple):
        items = tuple(_resolve_triton_binder_value(name, item) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else items
    elif isinstance(value, list):
        return [_resolve_triton_binder_value(name, item) for item in value]
    elif isinstance(value, dict):
        return {
            key: _resolve_triton_binder_value(name, item) for key, item in value.items()
        }
    else:
        return value


def _scalar(node: torch.fx.Node, values: Sequence[ir.Value]) -> ir.Value:
    target = {torch.sym_max: max, torch.sym_min: min}.get(node.target, node.target)
    if target is torch.sym_sum:
        return reduce(tvm_ffi.arith.add, values, constant(0))
    elif target is operator.pow:
        [base] = values
        _, exponent = node.args
        return _power(base, exponent)
    elif target in (operator.neg, operator.not_, torch.sym_not):
        (value,) = values
        return (
            tvm_ffi.arith.neg(value)
            if target is operator.neg
            else tvm_ffi.arith.not_(value)
        )
    else:
        name = getattr(target, "__name__", "")
        if (
            target in (max, min) or getattr(operator, name, None) is target
        ) and ir.Context.current.is_registered_operation(
            f"tvm_ffi_arith.{name.rstrip('_')}"
        ):
            return arithmetic(name.rstrip("_"), *values)
        raise NotImplementedError(f"unsupported FX call: {target}")


class TridentFxImporter:
    def __init__(self, *, context: ir.Context, specialization_id: int) -> None:
        self.context: ir.Context = context
        self.specialization_id: int = specialization_id
        with context, ir.Location.unknown(context):
            self.module: ir.Module = ir.Module.create()
        self.values: dict[torch.fx.Node, ImportedValue] = {}
        self.symbols: dict[sympy.Basic, ir.Value] = {}
        self.input_paths: dict[str, list[int | str]] = {}
        self.specialization_guards: list[ASTCode] = []

    def _bind(self, node: torch.fx.Node, value: ImportedValue) -> None:
        self.values[node] = value
        metadata = node.meta.get("val")
        if isinstance(
            metadata, (torch.SymInt, torch.SymFloat, torch.SymBool)
        ) and isinstance(value, ir.Value):
            self.symbols[metadata.node.expr] = value
        if isinstance(metadata, torch.Tensor) and isinstance(value, ir.Value):
            # Bind bare input shape symbols to runtime metadata. Composite
            # expressions are evaluated from their symbols, never from hints.
            for index, size in enumerate(metadata.shape):
                if (
                    isinstance(size, torch.SymInt)
                    and size.node.expr.is_Symbol
                    and size.node.expr not in self.symbols
                ):
                    self.symbols[size.node.expr] = tvm_ffi.abi.to(
                        tvm_ffi.api.tensor_size(value, native(constant(index)))
                    )

    @cached_property
    def _convert_torch_enum(self) -> runtime.Function:
        return runtime.get_global_func("trident.runtime.torch_enum_to_int")

    def _import_binary(
        self,
        kernel: triton.compiler.CompiledKernel,
        node: torch.fx.Node,
        loc: ir.Location,
    ) -> ir.Attribute:
        # Each imported specialization gets a unique symbol namespace from the
        # graph module.  FX node names are unique within an imported graph, so the
        # pair is sufficient to keep binaries distinct after module merging.
        binary_name = f"_trident_s{self.specialization_id}_{node.name}"
        if FLAGTREE_BACKEND == "hcu":
            target, binary = self._hcu_object(kernel)
        else:
            target = f'#nvvm.target<chip = "sm_{kernel.metadata.target.arch}">'
            binary = kernel.asm["cubin"]
        module_op = self.module.operation
        module_op.attributes["gpu.container_module"] = ir.UnitAttr.get()
        if all(
            not isinstance(op, gpu.BinaryOp) or op.sym_name != binary_name
            for op in self.module.body.operations
        ):
            encoded = "".join(f"\\{byte:02X}" for byte in binary)
            gpu_object = ir.Attribute.parse(f'#gpu.object<{target}, "{encoded}">')
            with ir.InsertionPoint(self.module.body):
                gpu.binary(
                    binary_name,
                    ir.ArrayAttr.get([gpu_object]),
                    offloading_handler=ir.Attribute.parse("#gpu.select_object"),
                    loc=loc,
                )
        return ir.Attribute.parse(f"@{binary_name}::@{kernel.metadata.name}")

    @staticmethod
    def _hcu_object(
        kernel: triton.compiler.CompiledKernel,
    ) -> tuple[str, bytes | bytearray]:
        metadata = kernel.metadata
        target = metadata.target
        if target.backend != "hip":
            raise RuntimeError(
                f"FlagTree Hcu produced an unexpected target backend: {target.backend!r}"
            )
        arch = str(target.arch)
        if re.fullmatch(r"gfx[0-9a-z]+", arch) is None:
            raise RuntimeError(f"unsupported Hcu target architecture: {arch!r}")
        if int(getattr(metadata, "num_ctas", 1)) != 1:
            raise NotImplementedError(
                "Trident Hcu runtime does not support clustered launches"
            )
        if bool(getattr(metadata, "launch_cooperative_grid", False)):
            raise NotImplementedError(
                "Trident Hcu runtime does not support cooperative launches"
            )
        if int(getattr(metadata, "profile_scratch_size", 0) or 0) != 0:
            raise NotImplementedError(
                "Trident Hcu runtime does not support profiling scratch storage"
            )
        if int(getattr(metadata, "global_scratch_size", 0) or 0) != 0:
            raise NotImplementedError(
                "Trident Hcu runtime does not support global scratch storage"
            )
        if getattr(metadata, "kernel_init_hooks", None):
            raise NotImplementedError(
                "Trident Hcu runtime does not support kernel initialization hooks"
            )
        if bool(getattr(metadata, "use_dushmem", False)) or bool(
            getattr(metadata, "use_nvshmem", False)
        ):
            raise NotImplementedError(
                "Trident Hcu runtime does not support device-side SHMEM"
            )
        if any(getattr(metadata, "tensordesc_meta", ()) or ()):
            raise NotImplementedError(
                "Trident Hcu runtime does not support tensor descriptors"
            )

        hsaco = kernel.asm["hsaco"]
        if not isinstance(hsaco, (bytes, bytearray)):
            raise TypeError(
                f"expected Hcu hsaco to contain bytes, got {type(hsaco).__name__}"
            )
        return f'#rocdl.target<chip = "{arch}">', hsaco

    def argument(self, value: Any) -> ir.Value:
        """Import a non-container value without opening a failure scope."""
        if isinstance(value, torch.fx.Node):
            value = self.values[value]
        if isinstance(value, ir.Value):
            return value
        elif isinstance(value, (torch.fx.GraphModule, dict, tuple, list)):
            raise NotImplementedError(
                f"aggregate requires visitor construction: {value}"
            )
        elif isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return self.symbolic(value.node.expr)
        else:
            return constant(value)

    def native_launch_grid(self, grid: Sequence[Any]) -> list[ir.Value]:
        dimensions: list[ir.Value] = []
        for item in grid:
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[1], int)
            ):
                extent, divisor = item
                extent_value = self.argument(extent)
                added = arithmetic("add", extent_value, constant(divisor))
                numerator = arithmetic("sub", added, constant(1))
                divided = arithmetic("floordiv", numerator, constant(divisor))
                dimensions.append(divided)
            else:
                dimensions.append(self.argument(item))
        return dimensions

    def _record_kernel_specialization_guard(
        self,
        parameter: Any,
        name: str,
        triton_type: Any,
        descriptor: Any,
        operand: Any,
    ) -> None:
        """Expose baked Triton launch assumptions as dispatcher guards."""
        if bool(parameter.is_constexpr) or not isinstance(operand, torch.fx.Node):
            return
        source = _fx_guard_source(operand, self.input_paths)
        text: str | None = None
        if triton_type == "constexpr":
            if source is None:
                raise NotImplementedError(
                    f"cannot guard kernel constant specialization for {name}"
                )
            literal = (
                "True"
                if descriptor is True
                else "False"
                if descriptor is False
                else repr(descriptor)
                if isinstance(descriptor, (int, float, str))
                else None
            )
            if literal is None:
                raise NotImplementedError(
                    f"unsupported kernel constant specialization for {name}: "
                    f"{descriptor!r}"
                )
            text = f"{source} == {literal}"
        elif (
            descriptor == "D"
            and isinstance(triton_type, str)
            and not triton_type.startswith("*")
        ):
            if source is None:
                raise NotImplementedError(
                    f"cannot guard kernel divisibility specialization for {name}"
                )
            text = f"({source}) % 16 == 0"
        if text is None:
            return
        guard = _specialization_guard(text)
        if all(existing.key != guard.key for existing in self.specialization_guards):
            self.specialization_guards.append(guard)

    def argument_type(self, value: Any) -> ir.Type:
        if isinstance(value, torch.fx.Node):
            value = self.values[value]
        if isinstance(value, (list, tuple)):
            types = [self.argument_type(item) for item in value]
            return (
                tvm_ffi.api.TupleType.get(types)
                if isinstance(value, tuple)
                else array_type(types)
            )
        if isinstance(value, torch.dtype):
            return tvm_ffi.abi.IntType.get()
        return value.type if isinstance(value, ir.Value) else value_type(value)

    def build_arguments(self, arguments: Sequence[Any]) -> list[ir.Value]:
        """Construct arguments only; successful payloads never leave their bind."""
        arguments = [
            self.values[value] if isinstance(value, torch.fx.Node) else value
            for value in arguments
        ]
        result_types = _make_result_types(
            self.argument_type(value) for value in arguments
        )

        with ScopeStack() as stack:
            values: list[ir.Value] = []
            for argument in arguments:
                if isinstance(argument, torch.dtype):
                    current = checked_call(
                        "trident.runtime.tvm_ffi_to_torch_type",
                        [self.argument(argument)],
                        tvm_ffi.abi.IntType.get(),
                    )
                elif isinstance(argument, (tuple, list)):
                    type_ = self.argument_type(argument)
                    element_types = [tvm_ffi.monad.ResultType.get(type_)]
                    with BindScope(
                        element_types, self.build_arguments(argument)
                    ) as elements:
                        elements_arguments = elements.arguments
                        container_elements = (
                            list(elements_arguments) if argument else []
                        )
                        container_types = (
                            type_.types
                            if isinstance(type_, tvm_ffi.api.TupleType)
                            else [type_.element_type] * len(container_elements)
                        )
                        container_elements = [
                            tvm_ffi.api.upcast(target, element)
                            for element, target in zip(
                                container_elements, container_types, strict=True
                            )
                        ]
                        if isinstance(type_, tvm_ffi.api.TupleType):
                            container = tvm_ffi.api.tuple_construct(
                                type_, container_elements
                            )
                        else:
                            container = tvm_ffi.api.array_create(
                                type_, container_elements
                            )
                        yielded = [pure(container)]
                        elements.yield_(yielded)
                        elements_results = elements.results
                    current = elements_results
                else:
                    values.append(self.argument(argument))
                    continue
                values.extend(stack.bind(result_types, current))
            return stack.yield_([pure(value) for value in values or [constant(None)]])

    def import_program(
        self,
        program: torch.export.ExportedProgram,
        *,
        func_name: str,
        input_types: Mapping[str, ir.Type],
        input_paths: Mapping[str, list[int | str]],
    ) -> tvm_ffi.api.FuncOp:
        """Build execution with the original signature and bind FX inputs locally."""
        self.input_paths = {
            name: list(path) for name, path in input_paths.items()
        }
        producers: dict[str, torch.fx.Node] = {
            node.name: node for node in program.graph.nodes
        }
        outputs = [
            spec
            for spec in program.graph_signature.output_specs
            if spec.kind == OutputKind.USER_OUTPUT
        ]
        with (
            self.context,
            ir.Location.unknown(self.context),
            ir.InsertionPoint(self.module.body),
        ):
            payload_types: list[ir.Type] = [
                value_type(
                    spec.arg.value
                    if isinstance(spec.arg, ConstantArgument)
                    else producers[spec.arg.name].meta["val"]
                )
                for spec in outputs
            ]
            any_type = tvm_ffi.api.AnyType.get()
            function = tvm_ffi.api.FuncOp(
                func_name,
                ir.TypeAttr.get(
                    ir.FunctionType.get(list(input_types.values()), [any_type])
                ),
                sym_visibility=ir.StringAttr.get("private"),
            )
            block = function.add_entry_block()
            result_types = _make_result_types(payload_types)
            with ir.InsertionPoint(block):
                output_values = [
                    spec.arg.value
                    if isinstance(spec.arg, ConstantArgument)
                    else producers[spec.arg.name]
                    for spec in outputs
                ]
                parameters: dict[str, Scope] = {
                    name: Scope(value)
                    for name, value in zip(input_types, block.arguments, strict=True)
                }
                initial_values: list[Any] = []
                for spec in program.graph_signature.input_specs:
                    if (
                        not isinstance(spec.arg, ConstantArgument)
                        and spec.kind == InputKind.USER_INPUT
                    ):
                        name, *keys = input_paths[spec.arg.name]
                        value, parameters[name] = parameters[name].read(keys)
                        target = value_type(producers[spec.arg.name].meta["val"])
                        if value.type != target:
                            value = tvm_ffi.api.downcast(target, value)
                        initial_values.append(value)
                    else:
                        state = (
                            program.state_dict
                            if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER)
                            else program.constants
                        )
                        initial_values.append(
                            spec.arg.value
                            if isinstance(spec.arg, ConstantArgument)
                            else state[spec.target]
                        )
                with BindScope(
                    result_types, self.build_arguments(initial_values)
                ) as initialization:
                    initialization_arguments = initialization.arguments
                    for spec, value in zip(
                        program.graph_signature.input_specs,
                        initialization_arguments if initial_values else (),
                        strict=True,
                    ):
                        arg_name = spec.arg.name
                        if arg_name not in producers:
                            continue
                        self._bind(producers[arg_name], value)
                    yielded = self.visit(
                        iter(program.graph.nodes),
                        program.graph_module,
                        output_values,
                        result_types=result_types,
                    )
                    initialization.yield_(yielded)
                    initialization_results = initialization.results
                packed_any_type = tvm_ffi.api.AnyType.get()
                packed_result_type = tvm_ffi.monad.ResultType.get(packed_any_type)
                with BindScope(
                    [packed_result_type], initialization_results
                ) as packed_outputs:
                    packed_outputs_arguments = packed_outputs.arguments
                    packed_values = packed_outputs_arguments
                    if len(packed_values) == 1:
                        [packed_payload] = packed_values
                    else:
                        packed_payload = tvm_ffi.api.tuple_construct(
                            tvm_ffi.api.TupleType.get(
                                [packed_value.type for packed_value in packed_values]
                            ),
                            packed_values,
                        )
                    packed_outputs.yield_(
                        [pure(packed_payload, result_type=packed_result_type)]
                    )
                    packed_outputs_results = packed_outputs.results
                [packed_result] = packed_outputs_results
                packed_success, packed_payload = tvm_ffi.monad.unpack(packed_result)
                packed_success = tvm_ffi.abi.to(packed_success)
                packed_outcome = if_op(
                    native(packed_success), [packed_any_type], has_else=True
                )
                with ir.InsertionPoint(packed_outcome.then_block):
                    scf.yield_([packed_payload])
                with ir.InsertionPoint(packed_outcome.else_block):
                    packed_rejection = tvm_ffi.api.exception("GuardMatch")
                    scf.yield_([tvm_ffi.api.upcast(packed_any_type, packed_rejection)])
                [packed_result] = packed_outcome.results
                packed_return = [tvm_ffi.abi.constant_bool(True), packed_result]
                tvm_ffi.api.return_(*packed_return)
        return function

    def symbolic(self, expression: sympy.Basic) -> ir.Value:
        operations: dict[
            type[sympy.Basic], Callable[[ir.Value, ir.Value], ir.Value]
        ] = {
            sympy.Add: tvm_ffi.arith.add,
            sympy.Max: tvm_ffi.arith.max,
            sympy.Min: tvm_ffi.arith.min,
            sympy.Mul: tvm_ffi.arith.mul,
        }
        if expression in self.symbols:
            return self.symbols[expression]
        elif expression.is_Integer:
            return constant(operator.index(expression))
        elif expression.is_Float:
            return constant(float(expression))
        elif expression.func in operations:
            return reduce(
                operations[expression.func],
                (self.symbolic(argument) for argument in expression.args),
            )
        elif expression.func.__name__ in ("FloorDiv", "Mod", "PythonMod"):
            lhs, rhs = (self.symbolic(argument) for argument in expression.args)
            operation = (
                tvm_ffi.arith.floordiv
                if expression.func.__name__ == "FloorDiv"
                else tvm_ffi.arith.mod
            )
            return operation(lhs, rhs)
        elif expression.func is sympy.Pow:
            base, exponent = expression.args
            if exponent.is_Integer and exponent >= 0:
                return _power(self.symbolic(base), operator.index(exponent))
        raise NotImplementedError(
            f"unbound symbolic FX expression: {expression}; refusing to use a concrete hint"
        )

    def visit(
        self,
        nodes: Iterator[torch.fx.Node],
        graph_module: torch.fx.GraphModule,
        outputs: Sequence[Any],
        *,
        result_types: Sequence[ir.Type],
    ) -> list[ir.Value]:
        """Import each FX node and bind its Results before visiting the next node."""
        with ScopeStack() as stack:
            for node in nodes:
                if node.op in ("placeholder", "output"):
                    continue
                if node.op == "get_attr":
                    value = graph_module
                    for attribute in f"{node.target}".split("."):
                        value = getattr(value, attribute)
                    if isinstance(value, torch.fx.GraphModule):
                        pass
                    elif isinstance(value, (tuple, list)):
                        [value] = self.build_arguments([value])
                    else:
                        value = self.argument(value)
                elif node.op == "call_function":
                    target = node.target
                    if target is operator.getitem:
                        aggregate, index = node.args
                        imported = self.values[aggregate]
                        if not isinstance(imported, ir.Value):
                            value = imported[index]
                        else:
                            [value] = _container_get(
                                imported, index, value_type(node.meta["val"])
                            )
                    elif isinstance(target, torch._ops.OpOverload):
                        name = target._schema.name.removeprefix("aten::")
                        if name in {
                            "_assert_scalar",
                            "dim",
                            "sym_numel",
                            "sym_size",
                            "sym_storage_offset",
                            "sym_stride",
                        }:
                            arguments = node.args
                            if name == "_assert_scalar":
                                condition, *_ = arguments
                                arguments = (condition,)
                            values = [self.argument(value) for value in arguments]
                            operations = {
                                "dim": tvm_ffi.api.tensor_dim,
                                "sym_size": tvm_ffi.api.tensor_size,
                                "sym_storage_offset": tvm_ffi.api.tensor_storage_offset,
                                "sym_stride": tvm_ffi.api.tensor_stride,
                            }
                            if operation := operations.get(name):
                                tensor, *indices = values
                                value = tvm_ffi.abi.to(
                                    operation(
                                        tensor,
                                        *(native(value) for value in indices),
                                    )
                                )
                            elif name == "sym_numel":
                                [tensor], [argument] = (
                                    values,
                                    arguments,
                                )
                                value = reduce(
                                    tvm_ffi.arith.mul,
                                    (
                                        tvm_ffi.abi.to(
                                            tvm_ffi.api.tensor_size(
                                                tensor,
                                                native(constant(index)),
                                            )
                                        )
                                        for index in range(argument.meta["val"].dim())
                                    ),
                                    constant(1),
                                )
                            else:
                                assert name == "_assert_scalar"
                                [condition] = values
                                _, *messages = node.args
                                message, *_ = messages or ["FX assertion failed"]
                                cf.assert_(native(condition), message)
                                value = constant(None)
                        else:
                            target = node.target
                            assert isinstance(target, torch._ops.OpOverload)
                            schema = target._schema
                            scalar_arguments = [
                                index
                                for index, argument in enumerate(node.args)
                                if index < len(schema.arguments)
                                and schema.arguments[index].type.kind() == "TensorType"
                                and isinstance(
                                    argument.meta.get("val")
                                    if isinstance(argument, torch.fx.Node)
                                    else argument,
                                    (
                                        bool,
                                        int,
                                        float,
                                        torch.SymInt,
                                        torch.SymFloat,
                                        torch.SymBool,
                                    ),
                                )
                            ]
                            if (
                                scalar_arguments
                                and "Scalar" in target.overloadpacket.overloads()
                            ):
                                candidate = target.overloadpacket.Scalar._schema
                                if all(
                                    index < len(candidate.arguments)
                                    and candidate.arguments[index].name
                                    == schema.arguments[index].name
                                    and candidate.arguments[index].type.kind()
                                    in (
                                        "NumberType",
                                        "IntType",
                                        "FloatType",
                                        "BoolType",
                                    )
                                    for index in scalar_arguments
                                ):
                                    schema = candidate
                            arguments: list[Any] = []
                            for index, parameter in enumerate(schema.arguments):
                                if index < len(node.args):
                                    argument = node.args[index]
                                elif parameter.name in node.kwargs:
                                    argument = node.kwargs[parameter.name]
                                elif parameter.has_default_value():
                                    argument = parameter.default_value
                                else:
                                    raise ValueError(
                                        f"missing argument {parameter.name} for {node.target}"
                                    )
                                if isinstance(
                                    argument, (torch.layout, torch.memory_format)
                                ):
                                    argument = self._convert_torch_enum(argument)
                                arguments.append(argument)
                            metadata = node.meta.get("val")
                            payload_types = [
                                value_type(value)
                                for value in (
                                    (metadata,)
                                    if len(schema.returns) == 1
                                    else metadata or ()
                                )
                            ]
                            aten_result_types = _make_result_types(payload_types)
                            with BindScope(
                                aten_result_types, self.build_arguments(arguments)
                            ) as scope:
                                payloads = scope.arguments
                                name = schema.name.removeprefix("aten::")
                                registry_name = f"trident.aten.{name}" + (
                                    f".{schema.overload_name}"
                                    if schema.overload_name
                                    else ""
                                )
                                call = checked_call(
                                    registry_name,
                                    payloads if arguments else (),
                                    value_type(metadata),
                                )
                                if len(schema.returns) == 1:
                                    scope.yield_(call)
                                    bound_results = scope.results
                                else:
                                    with BindScope(
                                        aten_result_types, call
                                    ) as extraction:
                                        [array] = extraction.arguments
                                        extracted_result_types = _make_result_types(
                                            payload_types
                                        )

                                        with ScopeStack() as extracted_stack:
                                            values: list[ir.Value] = []
                                            for (
                                                index,
                                                type_,
                                            ) in enumerate(payload_types):
                                                values.extend(
                                                    extracted_stack.bind(
                                                        extracted_result_types,
                                                        _container_get(
                                                            array,
                                                            index,
                                                            type_,
                                                        ),
                                                    )
                                                )
                                            results = extracted_stack.yield_(
                                                [
                                                    pure(value)
                                                    for value in values
                                                    or [constant(None)]
                                                ]
                                            )
                                        extraction.yield_(results)
                                    scope.yield_(extraction.results)
                                    bound_results = scope.results
                            if len(schema.returns) <= 1:
                                [result] = bound_results
                                value = result
                            else:
                                value = tuple(bound_results)
                    elif isinstance(target, torch._ops.HigherOrderOperator):
                        if target.__name__ in (
                            "triton_kernel_wrapper_functional",
                            "triton_kernel_wrapper_mutation",
                        ):
                            loc = ir.Location.current
                            knodes = cast(dict[str, Any], node.kwargs["kwargs"])
                            constant_args_idx: int = node.kwargs["constant_args_idx"]
                            constant_args = cast(
                                dict[str, Any],
                                torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.get_constant_args(
                                    constant_args_idx
                                ),
                            )
                            kernel_idx: int = node.kwargs["kernel_idx"]
                            function: triton.KernelInterface = torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.get_kernel(
                                kernel_idx
                            )
                            device = triton.runtime.driver.active.get_current_device()
                            configs: list[triton.Config] = getattr(
                                function, "configs", []
                            )
                            best_config: triton.Config | None = getattr(
                                function, "best_config", None
                            )
                            while not isinstance(function, triton.JITFunction):
                                function = function.fn
                            (
                                kernel_cache,
                                kernel_key_cache,
                                _,
                                _,
                                binder,
                            ) = function.device_caches[device]
                            binder_values = {
                                **knodes,
                                **constant_args,
                            }
                            binder_args = {
                                parameter.name: _resolve_triton_binder_value(
                                    parameter.name,
                                    binder_values[parameter.name],
                                )
                                for parameter in function.params
                                if parameter.name in binder_values
                            }
                            config_kwargs = (
                                {}
                                if best_config is None
                                else _config_kwargs(best_config)
                            )
                            runtime_kwargs = {
                                "debug": binder_args.get("debug", function.debug)
                                or triton.knobs.runtime.debug,
                                "instrumentation_mode": triton.knobs.compilation.instrumentation_mode,
                            }
                            (
                                bound_arguments,
                                specialization,
                                options,
                            ) = binder(
                                **binder_args,
                                **config_kwargs,
                                **runtime_kwargs,
                            )
                            key: str = triton.runtime.jit.compute_cache_key(
                                kernel_key_cache,
                                specialization,
                                options,
                            )
                            kernel: triton.compiler.CompiledKernel | None = (
                                kernel_cache.get(key)
                            )
                            if kernel is None:
                                # Triton backends may inject compile options in
                                # JITFunction.run() after the binder call above.
                                # In that case the key reconstructed from the FX
                                # metadata does not identify the warmed cache
                                # entry. Compile the already-resolved
                                # specialization without launching it and use
                                # the returned kernel directly.
                                kernel = function.run(
                                    grid=(1,),
                                    warmup=True,
                                    **binder_args,
                                    **config_kwargs,
                                    **runtime_kwargs,
                                )
                            assert kernel is not None, (
                                f"failed to get compiled Triton kernel for {node.name}"
                            )
                            grids = node.kwargs["grid"]
                            rebuilt_grid: tuple[Any, ...] | None = None
                            if configs and best_config is not None:
                                config_index = _match_config_index(configs, best_config)
                                if config_index is not None:
                                    grid = grids[config_index]
                                else:
                                    best_kwargs = _config_kwargs(best_config)
                                    rebuilt: list[Any] = []
                                    for dimension_index, dimension in enumerate(grids[0]):
                                        operands = _cdiv_operands(dimension)
                                        if operands is None:
                                            rebuilt.append(dimension)
                                            continue
                                        extent, divisor = operands
                                        meta_key = _meta_key_for_grid_divisor(
                                            configs,
                                            grids,
                                            dimension_index,
                                            divisor,
                                        )
                                        if (
                                            meta_key is None
                                            or meta_key not in best_kwargs
                                        ):
                                            raise ValueError(
                                                "unable to rebuild autotune grid for "
                                                f"{best_config!r}"
                                            )
                                        rebuilt.append(
                                            (extent, int(best_kwargs[meta_key]))
                                        )
                                    rebuilt_grid = tuple(rebuilt)
                                    grid = rebuilt_grid
                            else:
                                [grid] = grids
                            rebuilt_dimensions = (
                                None
                                if rebuilt_grid is None
                                else self.native_launch_grid(grid)
                            )
                            arguments = cast(dict[str, Any], node.kwargs["kwargs"])
                            output_names: list[str] = node.kwargs.get(
                                "tensors_to_clone", []
                            )
                            specifications: dict[str, tuple[ir.Attribute, Any]] = {}
                            for parameter, (
                                triton_type,
                                descriptor,
                            ), (
                                compiled_name,
                                compiled_type,
                            ) in zip(
                                function.params,
                                specialization,
                                kernel.src.signature.items(),
                                strict=True,
                            ):
                                name = parameter.name
                                assert (compiled_name, compiled_type) == (
                                    name,
                                    triton_type,
                                ), (
                                    f"compiled Triton signature does not match its source parameter order: expected {(name, triton_type)!r}, got {(compiled_name, compiled_type)!r}"
                                )
                                if FLAGTREE_BACKEND == "hcu" and (
                                    isinstance(triton_type, tuple)
                                    or (
                                        isinstance(triton_type, str)
                                        and triton_type.startswith("tensordesc")
                                    )
                                ):
                                    raise NotImplementedError(
                                        "Trident Hcu runtime does not support "
                                        "tuple-valued or tensor-descriptor "
                                        "kernel arguments"
                                    )
                                if triton_type == "constexpr":
                                    constexpr_value = _constant_value_attribute(
                                        descriptor, name
                                    )
                                    specialization_attr = ir.Attribute.parse(
                                        f"#tvm_ffi_api.constant_specialization<value = {constexpr_value}>"
                                    )
                                else:
                                    if triton_type.startswith("*"):
                                        abi_type = "!llvm.ptr"
                                    elif triton_type in {
                                        "i1",
                                        "i16",
                                        "i32",
                                        "i64",
                                        "i8",
                                        "u1",
                                        "u16",
                                        "u32",
                                        "u64",
                                        "u8",
                                    }:
                                        abi_type = f"i{triton_type.removeprefix('i').removeprefix('u')}"
                                    elif triton_type in {"fp32", "fp64"}:
                                        abi_type = f"f{triton_type.removeprefix('fp')}"
                                    else:
                                        raise RuntimeError(
                                            f"unsupported Triton argument type: {triton_type}"
                                        )
                                    divisibility = (
                                        ", divisibility = 16"
                                        if descriptor == "D"
                                        else ""
                                    )
                                    specialization_attr = ir.Attribute.parse(
                                        f"#tvm_ffi_api.variable_specialization<kind = {abi_type}{divisibility}>"
                                    )
                                if name in arguments:
                                    operand = arguments[name]
                                elif name in bound_arguments:
                                    operand = bound_arguments[name]
                                else:
                                    raise RuntimeError(
                                        f"missing runtime argument for {name} of type {triton_type}"
                                    )
                                self._record_kernel_specialization_guard(
                                    parameter,
                                    name,
                                    triton_type,
                                    descriptor,
                                    operand,
                                )
                                specifications[name] = (
                                    specialization_attr,
                                    operand,
                                )

                            kernel_result_types = _make_result_types(
                                tvm_ffi.api.TensorType.get() for _ in output_names
                            )
                            with BindScope(
                                kernel_result_types,
                                self.build_arguments(
                                    [value for _, value in specifications.values()]
                                ),
                            ) as scope:
                                payloads = scope.arguments
                                operands = {
                                    name: (attribute, value)
                                    for (
                                        name,
                                        (attribute, _),
                                    ), value in zip(
                                        specifications.items(),
                                        payloads if specifications else (),
                                        strict=True,
                                    )
                                }
                                launch_result_types = _make_result_types(
                                    tvm_ffi.api.TensorType.get() for _ in output_names
                                )
                                operands = {**operands}
                                with ScopeStack() as launch_stack:
                                    for name in output_names:
                                        attribute, value = operands[name]
                                        [tensor] = launch_stack.bind(
                                            launch_result_types,
                                            checked_call(
                                                "trident.aten.clone",
                                                [value, constant(None)],
                                                tvm_ffi.api.TensorType.get(),
                                            ),
                                        )
                                        operands[name] = (
                                            attribute,
                                            tensor,
                                        )
                                    if rebuilt_dimensions is None:
                                        dimensions = launch_stack.bind(
                                            launch_result_types,
                                            self.build_arguments(grid),
                                        )
                                    else:
                                        dimensions = rebuilt_dimensions
                                    symbol = self._import_binary(kernel, node, loc)
                                    launched = tvm_ffi.api.kernel_launch(
                                        tvm_ffi.monad.ResultType.get(
                                            tvm_ffi.abi.NoneType.get()
                                        ),
                                        symbol,
                                        *(native(value) for value in dimensions),
                                        native(
                                            constant(
                                                kernel.metadata.num_warps
                                                * kernel.metadata.warp_size
                                            )
                                        ),
                                        native(constant(1)),
                                        native(constant(1)),
                                        [value for _, value in operands.values()],
                                        ir.ArrayAttr.get(
                                            [
                                                attribute
                                                for attribute, _ in operands.values()
                                            ]
                                        ),
                                        dynamic_shared_memory_size=arith.trunci(
                                            ir.IntegerType.get_signless(32),
                                            native(constant(kernel.metadata.shared)),
                                            loc=loc,
                                        ),
                                        loc=loc,
                                    )
                                    launch_stack.bind(launch_result_types, [launched])
                                    launch_outputs = [
                                        value
                                        for _, value in (
                                            operands[name] for name in output_names
                                        )
                                    ]
                                    yielded = launch_stack.yield_(
                                        [
                                            pure(value)
                                            for value in launch_outputs
                                            or [constant(None)]
                                        ]
                                    )
                                scope.yield_(yielded)
                                bound_results = scope.results
                            if output_names:
                                value = dict(
                                    zip(
                                        output_names,
                                        bound_results,
                                        strict=True,
                                    )
                                )
                            else:
                                [result] = bound_results
                                value = result
                        elif target.__name__ == "cond":
                            (
                                predicate,
                                true_graph,
                                false_graph,
                                operands,
                            ) = node.args
                            branch_types = _make_result_types(
                                value_type(element) for element in node.meta["val"]
                            )
                            with BindScope(
                                branch_types,
                                self.build_arguments([*operands, predicate]),
                            ) as scope:
                                payloads = scope.arguments
                                *operand_values, condition = payloads
                                conditional = if_op(
                                    native(condition),
                                    branch_types,
                                    has_else=True,
                                )

                                for block, graph in (
                                    (conditional.then_block, true_graph),
                                    (conditional.else_block, false_graph),
                                ):
                                    child = self.values[graph]
                                    assert isinstance(child, torch.fx.GraphModule)
                                    importer = TridentFxImporter(
                                        context=self.context,
                                        specialization_id=self.specialization_id,
                                    )
                                    importer.module = self.module
                                    importer.input_paths = self.input_paths
                                    importer.specialization_guards = (
                                        self.specialization_guards
                                    )
                                    with ir.InsertionPoint(block):
                                        placeholders = [
                                            n
                                            for n in child.graph.nodes
                                            if n.op == "placeholder"
                                        ]
                                        for placeholder, operand in zip(
                                            placeholders,
                                            operand_values,
                                            strict=True,
                                        ):
                                            importer._bind(placeholder, operand)
                                        output = next(
                                            n
                                            for n in child.graph.nodes
                                            if n.op == "output"
                                        )
                                        (cond_outputs,) = output.args
                                        yielded = importer.visit(
                                            iter(child.graph.nodes),
                                            child,
                                            cond_outputs,
                                            result_types=branch_types,
                                        )
                                        scf.yield_(yielded)
                                scope.yield_(conditional.results)
                                bound_results = scope.results
                            if node.meta["val"]:
                                value = tuple(bound_results)
                            else:
                                [result] = bound_results
                                value = result
                        else:
                            raise NotImplementedError(
                                f"unsupported higher-order FX operation: {target}"
                            )
                    else:
                        arguments = node.args
                        if node.target is torch.sym_sum and len(arguments) == 1:
                            [argument] = arguments
                            if isinstance(argument, (tuple, list)):
                                arguments = argument
                        if node.target is operator.pow:
                            base, exponent = node.args
                            if not isinstance(exponent, int) or exponent < 0:
                                raise NotImplementedError(
                                    "symbolic integer power requires a nonnegative constant exponent"
                                )
                            arguments = (base,)
                        if not any(
                            isinstance(
                                self.values[value]
                                if isinstance(value, torch.fx.Node)
                                else value,
                                (tuple, list),
                            )
                            for value in arguments
                        ):
                            value = _scalar(
                                node,
                                [self.argument(value) for value in arguments],
                            )
                        else:
                            scalar_result_types = [
                                tvm_ffi.monad.ResultType.get(
                                    value_type(node.meta["val"])
                                )
                            ]
                            with BindScope(
                                scalar_result_types,
                                self.build_arguments(arguments),
                            ) as scope:
                                payloads = scope.arguments
                                [result_type] = scalar_result_types
                                yielded = [
                                    pure(
                                        _scalar(node, payloads),
                                        result_type=result_type,
                                    )
                                ]
                                scope.yield_(yielded)
                                bound_results = scope.results
                            [result] = bound_results
                            value = result
                else:
                    raise NotImplementedError(
                        f"unsupported FX node: {node.format_node()}"
                    )
                leaves, structure = pytree.tree_flatten(value)
                results = {
                    index: leaf
                    for index, leaf in enumerate(leaves)
                    if isinstance(leaf, ir.Value)
                    and isinstance(leaf.type, tvm_ffi.monad.ResultType)
                }
                if results:
                    arguments = stack.bind(result_types, [*results.values()])
                    for index, argument in zip(results, arguments, strict=True):
                        leaves[index] = (
                            None
                            if isinstance(argument.type, tvm_ffi.abi.NoneType)
                            else argument
                        )
                    value = pytree.tree_unflatten(leaves, structure)
                self._bind(node, value)
            arguments = stack.bind(result_types, self.build_arguments(outputs))
            return stack.yield_(
                [
                    pure(value, result_type=result_type)
                    for value, result_type in zip(
                        arguments or [constant(None)], result_types, strict=True
                    )
                ]
            )
