# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Import FX graphs and compiled Triton kernels into semantic MLIR.

All stored frontend values use TVM FFI types, including symbolic scalars.
ATen call order, tensor aliases, and mutations are preserved.
"""

from __future__ import annotations

import logging
import math
import operator
import weakref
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
    TensorArgument,
)
from torch.utils import _pytree as pytree

from trident.core import ir
from trident.core.dialects import arith, cf, gpu, scf, tvm_ffi
from trident.utils.containers import container_read
from trident.utils.monad import BindScope, ScopeStack, checked_call, pure
from trident.utils.types import array_type, value_type
from trident.utils.values import (
    arithmetic,
    constant,
    native,
)

from .guards.scope import Scope

ImportedValue: TypeAlias = (
    ir.Value
    | tuple["ImportedValue", ...]
    | list["ImportedValue"]
    | dict[str, "ImportedValue"]
    | torch.fx.GraphModule
    | None
)


def _constant_value_attribute(value: Any, name: str) -> ir.Attribute:
    if value is None:
        return ir.UnitAttr.get()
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


def _triton_source(node):
    from .triton_dispatch import _SOURCE_TUNERS

    wrapped = torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.get_kernel(
        node.kwargs["kernel_idx"]
    )
    source = _SOURCE_TUNERS.get(wrapped, wrapped)
    if isinstance(source, triton.JITFunction):
        return wrapped, None
    if isinstance(wrapped, triton.runtime.autotuner.Autotuner):
        return wrapped, wrapped
    raise RuntimeError("Unsupported Triton launch wrapper")


def _check_static_launch(metadata):
    if (
        tuple(getattr(metadata, "cluster_dims", (1, 1, 1))) != (1, 1, 1)
        or getattr(metadata, "num_ctas", 1) != 1
        or getattr(metadata, "global_scratch_size", 0)
        or getattr(metadata, "profile_scratch_size", 0)
        or getattr(metadata, "launch_cooperative_grid", False)
        or getattr(metadata, "launch_pdl", False)
    ):
        raise RuntimeError("Unsupported static Triton launch metadata")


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


def _known_dtype(node, known):
    """Only propagate dtype, never the alignment of the source pointer."""
    aten = torch.ops.aten
    target = node.target
    args = node.args
    if target in (
        aten.empty.memory_format,
        aten.empty_strided.default,
        aten.empty_like.default,
        aten.new_empty.default,
        aten.new_empty_strided.default,
        aten._to_copy.default,
        aten.to.dtype_layout,
        aten.to.dtype,
        aten.to.device,
    ):
        dtype = node.kwargs.get("dtype")
        if target == aten.to.dtype and len(args) > 1:
            dtype = args[1]
        elif target == aten.to.device and len(args) > 2:
            dtype = args[2]
        if dtype is not None:
            return isinstance(dtype, torch.dtype)
        if target in (aten.empty.memory_format, aten.empty_strided.default):
            return False
    elif target not in (
        aten.clone.default,
        aten.reshape.default,
        aten.view.default,
        aten.transpose.int,
        aten.contiguous.default,
        aten.permute.default,
        aten.t.default,
        aten.detach.default,
        aten.alias.default,
        aten._unsafe_view.default,
        aten.slice.Tensor,
        aten.select.int,
        aten.expand.default,
    ):
        return False
    source = args[0] if args else node.kwargs.get("self")
    return isinstance(source, torch.fx.Node) and source in known


class TridentFxImporter:
    def __init__(
        self,
        *,
        context: ir.Context,
        specialization_id: int,
        owner=None,
        warmup_values=None,
    ) -> None:
        self.context: ir.Context = context
        self.specialization_id: int = specialization_id
        self.owner = owner
        self.warmup_values = warmup_values or {}
        self.dispatch_enabled = False
        self._known_dtypes = set()
        with context, ir.Location.unknown(context):
            self.module: ir.Module = ir.Module.create()
        self.values: dict[torch.fx.Node, ImportedValue] = {}
        self.symbols: dict[sympy.Basic, ir.Value] = {}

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
        launches = [
            n
            for n in program.graph.nodes
            if getattr(n.target, "__name__", "")
            in ("triton_kernel_wrapper_functional", "triton_kernel_wrapper_mutation")
        ]
        nested_launch = any(
            isinstance(module, torch.fx.GraphModule)
            and module is not program.graph_module
            and any(
                getattr(n.target, "__name__", "")
                in (
                    "triton_kernel_wrapper_functional",
                    "triton_kernel_wrapper_mutation",
                )
                for n in module.graph.nodes
            )
            for module in program.graph_module.modules()
        )
        self.dispatch_enabled = (
            self.owner is not None and len(launches) == 1 and not nested_launch
        )
        producers: dict[str, torch.fx.Node] = {
            node.name: node for node in program.graph.nodes
        }
        if self.dispatch_enabled:
            from .backend import TridentGraphModule

            if isinstance(self.owner, TridentGraphModule):
                examples = pytree.tree_leaves(program.example_inputs)
                for spec, example in zip(
                    program.graph_signature.input_specs, examples, strict=True
                ):
                    if (
                        spec.kind == InputKind.USER_INPUT
                        and isinstance(spec.arg, TensorArgument)
                        and input_paths.get(spec.arg.name)
                        and type(example) is torch.Tensor
                        and producers[spec.arg.name].op == "placeholder"
                    ):
                        self._known_dtypes.add(producers[spec.arg.name])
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
                        self._bind(producers[spec.arg.name], value)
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
                packed_outcome = scf.IfOp(
                    native(packed_success),
                    [tvm_ffi.abi.BoolType.get(), packed_any_type],
                    has_else=True,
                )
                with ir.InsertionPoint(packed_outcome.then_block):
                    scf.yield_([tvm_ffi.abi.constant_bool(True), packed_payload])
                with ir.InsertionPoint(packed_outcome.else_block):
                    is_exc = tvm_ffi.api.isa(
                        packed_payload, tvm_ffi.api.ExceptionType.get()
                    )
                    exc_branch = scf.IfOp(
                        is_exc,
                        [tvm_ffi.abi.BoolType.get(), packed_any_type],
                        has_else=True,
                    )
                    with ir.InsertionPoint(exc_branch.then_block):
                        scf.yield_([tvm_ffi.abi.constant_bool(True), packed_payload])
                    with ir.InsertionPoint(exc_branch.else_block):
                        is_tls = tvm_ffi.api.isa(
                            packed_payload, tvm_ffi.abi.BoolType.get()
                        )
                        tls_branch = scf.IfOp(
                            is_tls,
                            [tvm_ffi.abi.BoolType.get(), packed_any_type],
                            has_else=True,
                        )
                        with ir.InsertionPoint(tls_branch.then_block):
                            scf.yield_(
                                [
                                    tvm_ffi.abi.constant_bool(False),
                                    tvm_ffi.api.upcast(packed_any_type, constant(None)),
                                ]
                            )
                        with ir.InsertionPoint(tls_branch.else_block):
                            rejection = tvm_ffi.api.exception("GuardMatch")
                            scf.yield_(
                                [
                                    tvm_ffi.abi.constant_bool(True),
                                    tvm_ffi.api.upcast(packed_any_type, rejection),
                                ]
                            )
                        scf.yield_(tls_branch.results)
                    scf.yield_(exc_branch.results)
                packed_return = packed_outcome.results
                tvm_ffi.api.return_(*packed_return)
        return function

    def build_triton_dispatch(
        self,
        node,
        wrapped,
        tuner,
        operands,
        specifications,
        binding,
        binder_args,
        config_kwargs,
        device,
        jit_fn,
        loc,
        launch_stack,
        launch_result_types,
    ):
        from .triton_dispatch import (
            DispatchSite,
            ArgSchema,
            validate_grids,
            LayoutCatalog,
            supported_launch,
            emit_dynamic_hit_region,
            build_function_route_spec,
            emit_function_route_fallback,
            function_route_attr,
            register_fallback,
            emit_fallback,
            resolve_kernel_spec,
            _runtime_kwargs,
        )

        bound_arguments, _, options = binding

        configs = tuple(getattr(wrapped, "configs", ()))
        if len(node.kwargs["grid"]) not in (1, len(configs) or 1):
            raise RuntimeError("unpruned configs and symbolic grids do not correspond")
        names = tuple(operands)
        fx_operands = [v for _, v in specifications.values()]

        def grid_slot(value):
            if isinstance(value, int):
                return ("const", value)
            if isinstance(value, torch.fx.Node):
                if value not in fx_operands:
                    fx_operands.append(value)
                return ("operand", fx_operands.index(value))
            raise TypeError(f"unsupported symbolic grid leaf: {value!r}")

        grids = tuple(tuple(grid_slot(v) for v in grid) for grid in node.kwargs["grid"])
        if len(grids) == 1 and configs:
            if any(c.kwargs != configs[0].kwargs for c in configs[1:]):
                raise RuntimeError(
                    "Cannot share one grid across different config kwargs"
                )
            grids *= len(configs)
        extras = fx_operands[len(operands) :]
        runtime_values = self.warmup_values.get(node.name, {})
        dispatch_values = [v for _, v in operands.values()]
        for value in extras:
            [extra] = launch_stack.bind(
                launch_result_types, self.build_arguments([value])
            )
            # Scalar expressions visited before the HOP are already Result values.
            if isinstance(extra.type, tvm_ffi.monad.ResultType):
                raise RuntimeError("grid scalar must be bound outside dispatch")
            dispatch_values.append(extra)
        values = [runtime_values.get(name, bound_arguments.get(name)) for name in names]
        for extra in extras:
            values.append(_resolve_triton_binder_value("grid", extra))
        call_indices = tuple(
            (name, names.index(name)) for name in node.kwargs["kwargs"]
        )
        constants = dict(
            torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.get_constant_args(
                node.kwargs["constant_args_idx"]
            )
        )

        # BindScope exposes block arguments. Consult the original sources
        # for literals and dtype, never for the final pointer alignment.
        def fixed_source(source):
            if type(source) is float and math.isnan(source):
                # The ABI is fixed, but a NaN cannot satisfy literal equality.
                return False
            if isinstance(source, torch.fx.Node):
                if source in self._known_dtypes:
                    return True
                source = self.values[source]
            if isinstance(source, ir.Value):
                return getattr(source.owner, "name", "") in (
                    "tvm_ffi_abi.constant.int",
                    "tvm_ffi_abi.constant.bool",
                    "tvm_ffi_abi.constant.float",
                    "tvm_ffi_abi.constant.none",
                    "tvm_ffi_api.constant.str",
                    "arith.constant",
                )
            return source is None or type(source) in (int, bool, float, str)

        site_index = len(self.owner._dispatch_sites)
        site = DispatchSite(
            weakref.ref(self.owner),
            self.specialization_id,
            tuner,
            jit_fn,
            names,
            configs,
            grids,
            call_indices,
            constants,
            f"trident.dispatch.{id(self.owner)}.{self.specialization_id}.{site_index}",
            fixed_indices=frozenset(
                i for i, source in enumerate(fx_operands) if fixed_source(source)
            ),
        )
        best = getattr(wrapped, "best_config", None)
        spec = None
        if (
            best is not None
            and best in configs
            and runtime_values.keys() >= node.kwargs["kwargs"].keys()
        ):
            try:
                index = configs.index(best)
                call_kwargs = {name: values[i] for name, i in call_indices}
                call_kwargs.update(constants)
                selected = configs[index].all_kwargs()
                # Compare argument sources by identity, never by tensor equality.
                if not (
                    device == triton.runtime.driver.active.get_current_device()
                    and binder_args.keys() == call_kwargs.keys()
                    and all(binder_args[k] is v for k, v in call_kwargs.items())
                    and config_kwargs.keys() == selected.keys()
                    and all(config_kwargs[k] is v for k, v in selected.items())
                    and _runtime_kwargs(jit_fn, call_kwargs).items() <= options.items()
                ):
                    binding = None
                spec = resolve_kernel_spec(site, values, index, binding=binding)
            except (KeyError, ValueError, RuntimeError, TypeError) as exc:
                logging.getLogger(__name__).debug(
                    "Cannot resolve kernel spec for %s: %s", node.name, exc
                )
        if spec is not None and not supported_launch(spec):
            # Neither Host launch op supplies scratch or cooperative/PDL flags.
            logging.getLogger(__name__).debug(
                "Unsupported launch metadata for %s", node.name
            )
            spec = None
        site.device = triton.runtime.driver.active.get_current_device()
        register_fallback(site, self.owner)
        self.owner._dispatch_sites.append(site)
        if spec is not None:
            config_indices = tuple(spec.config_indices)
            indices = tuple(
                i for i in range(len(dispatch_values)) if i not in config_indices
            )
            schema = ArgSchema(
                indices,
                tuple(
                    names[i] if i < len(names) else f"grid_{i - len(names)}"
                    for i in indices
                ),
                tuple(str(dispatch_values[i].type) for i in indices),
                config_indices,
            )

            site.arg_schema = schema
            site.seed_spec = spec
            try:
                validate_grids(site)
                site.layout_catalog = LayoutCatalog(site)
            except ValueError as exc:
                logging.getLogger(__name__).debug("Cannot route %s: %s", node.name, exc)
                site.arg_schema = site.seed_spec = None
                return emit_fallback(dispatch_values, site.fallback_name)

            planned = build_function_route_spec(
                site,
                spec,
                dispatch_values,
                values,
                f"s_{id(self.owner)}_{self.specialization_id}_{site_index}",
            )
            if planned is None:
                site.arg_schema = site.seed_spec = None
                site.layout_catalog = None
                return emit_fallback(dispatch_values, site.fallback_name)
            route, site.seed_key = planned
            site.function_route_spec = route
            dispatch = ir.Operation.create(
                tvm_ffi.api.TritonDispatchOp.OPERATION_NAME,
                results=[tvm_ffi.monad.ResultType.get(tvm_ffi.abi.NoneType.get())],
                operands=dispatch_values,
                attributes={"functionRoute": function_route_attr(route)},
                regions=2,
                loc=loc,
            ).opview
            emit_dynamic_hit_region(
                dispatch, dispatch_values, site, site.layout_catalog
            )
            emit_function_route_fallback(
                dispatch, dispatch_values, site.fallback_name, len(route.fields)
            )
            return dispatch.result
        return emit_fallback(dispatch_values, site.fallback_name)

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
                    if self.dispatch_enabled:
                        if getattr(
                            getattr(target, "_schema", None), "is_mutable", False
                        ):
                            self._known_dtypes.clear()
                        elif _known_dtype(node, self._known_dtypes):
                            self._known_dtypes.add(node)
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
                            if self.dispatch_enabled:
                                function, tuner = _triton_source(node)
                            else:
                                function = torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.get_kernel(
                                    node.kwargs["kernel_idx"]
                                )
                                tuner = None
                            wrapped = function
                            device = triton.runtime.driver.active.get_current_device()
                            configs: list[triton.Config] = getattr(
                                function, "configs", []
                            )
                            best_config: triton.Config | None = getattr(
                                function, "best_config", None
                            )
                            while not isinstance(function, triton.JITFunction):
                                function = function.fn
                            from .triton_dispatch import (
                                bind_kernel_arguments,
                                lookup_compiled_kernel,
                            )

                            if self.dispatch_enabled:
                                warmup = self.warmup_values.get(node.name, {})
                                if tuner is None and not warmup.keys() >= knodes.keys():
                                    raise RuntimeError(
                                        "Missing real Triton warmup arguments"
                                    )
                                binder_values = {**knodes, **warmup, **constant_args}
                            else:
                                binder_values = {**knodes, **constant_args}
                            binder_args = {
                                parameter.name: _resolve_triton_binder_value(
                                    parameter.name,
                                    binder_values[parameter.name],
                                )
                                for parameter in function.params
                                if parameter.name in binder_values
                            }
                            if tuner is not None and best_config is None and configs:
                                # Populate config-only operand slots for the callback.
                                # Only a known warmup selection can seed a route.
                                best_config = configs[0]
                            config_kwargs = (
                                {} if best_config is None else best_config.all_kwargs()
                            )
                            binding = bind_kernel_arguments(
                                function, device, binder_args, config_kwargs
                            )
                            bound_arguments, specialization, options = binding
                            arguments = cast(dict[str, Any], node.kwargs["kwargs"])
                            output_names: list[str] = node.kwargs.get(
                                "tensors_to_clone", []
                            )
                            specifications: dict[
                                str, tuple[ir.Attribute | None, Any]
                            ] = {}
                            if tuner is not None:
                                for parameter in function.params:
                                    name = parameter.name
                                    specifications[name] = (
                                        None,
                                        arguments[name]
                                        if name in arguments
                                        else bound_arguments[name],
                                    )
                            else:
                                kernel = lookup_compiled_kernel(
                                    function,
                                    device,
                                    specialization,
                                    options,
                                    missing_message=f"failed to get compiled Triton kernel for {node.name}",
                                )
                                if self.dispatch_enabled:
                                    _check_static_launch(kernel.metadata)
                                grids = node.kwargs["grid"]
                                if (
                                    len(grids) > 1
                                    and configs
                                    and best_config is not None
                                ):
                                    grid = grids[configs.index(best_config)]
                                else:
                                    [grid] = grids
                                from .triton_dispatch import (
                                    build_jit_guard,
                                    specialization_attr,
                                )

                                guards = build_jit_guard(
                                    function,
                                    specialization,
                                    [bound_arguments[p.name] for p in function.params],
                                )
                                for parameter, (triton_type, _), guard, (
                                    compiled_name,
                                    compiled_type,
                                ) in zip(
                                    function.params,
                                    specialization,
                                    guards,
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
                                    if name in arguments:
                                        operand = arguments[name]
                                    elif name in bound_arguments:
                                        operand = bound_arguments[name]
                                    else:
                                        raise RuntimeError(
                                            f"missing runtime argument for {name} of type {triton_type}"
                                        )
                                    # Annotated integers retain their physical slot
                                    # even when Triton returns a constant descriptor.
                                    specifications[name] = (
                                        specialization_attr(guard),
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
                                    if tuner is not None:
                                        launched = self.build_triton_dispatch(
                                            node,
                                            wrapped,
                                            tuner,
                                            operands,
                                            specifications,
                                            binding,
                                            binder_args,
                                            config_kwargs,
                                            device,
                                            function,
                                            loc,
                                            launch_stack,
                                            launch_result_types,
                                        )
                                    else:
                                        dimensions = launch_stack.bind(
                                            launch_result_types,
                                            self.build_arguments(grid),
                                        )
                                        cubin = kernel.asm["cubin"]
                                        binary_name = f"_trident_s{self.specialization_id}_{node.name}"
                                        module_op = self.module.operation
                                        module_op.attributes["gpu.container_module"] = (
                                            ir.UnitAttr.get()
                                        )
                                        if all(
                                            not isinstance(op, gpu.BinaryOp)
                                            or op.sym_name != binary_name
                                            for op in self.module.body.operations
                                        ):
                                            cubin_mlir: str = "".join(
                                                f"\\{byte:02X}" for byte in cubin
                                            )
                                            gpu_object = ir.Attribute.parse(
                                                f'#gpu.object<#nvvm.target<chip = "sm_{kernel.metadata.target.arch}">, '
                                                f'"{cubin_mlir}">'
                                            )
                                            with ir.InsertionPoint(self.module.body):
                                                gpu.binary(
                                                    binary_name,
                                                    ir.ArrayAttr.get([gpu_object]),
                                                    offloading_handler=ir.Attribute.parse(
                                                        "#gpu.select_object"
                                                    ),
                                                    loc=loc,
                                                )
                                        symbol = ir.Attribute.parse(
                                            f"@{binary_name}::@{kernel.metadata.name}"
                                        )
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
                                                native(
                                                    constant(kernel.metadata.shared)
                                                ),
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
                                conditional = scf.IfOp(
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
