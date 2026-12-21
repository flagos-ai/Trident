# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import copy
import gc
import inspect
import operator
import time
import traceback
import warnings
from collections.abc import Callable
from dataclasses import replace
from itertools import islice
from typing import TYPE_CHECKING, Any, Final

import sympy
import torch
import tvm_ffi as runtime
import tvm_ffi.utils as runtime_utils
from torch.export._trace import _extract_fake_inputs
from torch.export.graph_signature import (
    InputKind,
    SymBoolArgument,
    SymFloatArgument,
    SymIntArgument,
    TensorArgument,
)
from torch.utils import _pytree as pytree

from trident.core import (
    ir,
    passmanager,
    register_all_dialects,
    register_all_passes,
)
from trident.core.dialects import gpu, transform, tvm_ffi
from trident.core.execution_engine import ExecutionEngine
from trident.ffi import Exception
from trident.utils.runtime import find_runtime_libraries
from trident.utils.types import array_type, value_type

from . import pytree as _pytree  # noqa: F401 - Register scalar nodes before export.
from .guards import parse_guards
from .guards.scope import Scope
from .guards.tree import Root
from .importer import TridentFxImporter
from .triton_dispatch import (
    apply_dispatch_update_to_trial,
    capture_triton_tuners,
    canonical_body_key,
    KernelRecord,
    launch_kind,
    make_launch_layout,
    supported_launch,
    eligible,
    FunctionRouteVersion,
)

if TYPE_CHECKING:
    from torch.export.dynamic_shapes import _DimHint


def _map_containers(value: Any, convert: Callable[[Any], Any]) -> Any:
    """Convert leaves while preserving Python containers and unpacking FFI Arrays."""
    if isinstance(value, (runtime.Array, list)):
        return [_map_containers(element, convert) for element in value]
    elif isinstance(value, tuple):
        return tuple(_map_containers(element, convert) for element in value)
    elif isinstance(value, dict):
        return {
            key: _map_containers(element, convert) for key, element in value.items()
        }
    else:
        return convert(value)


def _install_function_route(installer, key, payload):
    if not isinstance(key, tuple) or not key:
        raise ValueError("Function route key must be a nonempty tuple")
    return installer(*key, payload)


def _resource_key(key):
    return key.device, key.arch, key.kernel_name, key.cubin_sha256, key.cubin_len


def _launch_payload(version, key, entry, grid_id, resolved):
    abi_id, slots = resolved
    extra = (slots, len(version.layout_catalog.candidate_specs)) if abi_id == -1 else ()
    return runtime.get_global_func("trident.runtime.make_launch_record")(
        entry,
        grid_id,
        abi_id,
        key.block,
        key.cluster,
        key.shared,
        launch_kind(key),
        *extra,
    )


def prepare_record(version, spec):
    """Prepare a launch without publishing any ownership in the route version."""
    site = version.site
    if site.arg_schema != version.schema or site.device != version.device:
        raise ValueError("Triton dispatch schema or device changed")
    if (
        not supported_launch(spec)
        or len(spec.specializations) != version.layout_catalog.arity
    ):
        raise ValueError("Unsupported Triton launch metadata")
    grid_id = version.grid_catalog.resolve(spec.grid, spec)
    if grid_id is None:
        raise ValueError("Unknown Triton dispatch grid")
    grid = version.grid_catalog.entries[grid_id]
    layout = make_launch_layout(site, spec)
    resolved = version.layout_catalog.resolve(layout)
    if resolved is None:
        raise ValueError("Unsupported Triton launch layout")

    key = canonical_body_key(site, spec)
    record = version.bodies.get(key)
    if record is not None:
        if record.cubin != spec.cubin or record.layout != layout or record.grid != grid:
            raise RuntimeError("Triton dispatch body collision")
        return record

    resource = _resource_key(key)
    entry = version.resources.get(resource)
    if entry is None:
        entry = runtime.get_global_func("trident.runtime.load_kernel_entry")(
            spec.cubin, key.kernel_name, key.device, key.arch
        )
        site.kernel_load_count += 1
        owner = site.owner()
        if owner is not None:
            owner._kernel_load_count += 1
    elif version.resource_cubins[resource] != spec.cubin:
        raise RuntimeError("Triton dispatch cubin collision")
    payload = _launch_payload(version, key, entry, grid_id, resolved)
    return KernelRecord(key, spec.cubin, version.schema, payload, layout, grid, entry)


def _publish_record(version, words, record):
    try:
        result = _install_function_route(version.installer, words, record.payload)
        if result is not None:
            raise RuntimeError(f"Triton function installer failed: {result}")
    except BaseException as exc:
        # A v3 conflict clears the native table, unlike other install errors.
        if "trident route map conflict for key" in str(exc):
            version.invalidate()
        raise
    try:
        resource = _resource_key(record.body_key)
        version.resources[resource] = record.kernel_entry
        version.resource_cubins[resource] = record.cubin
        version.bodies[record.body_key] = record
        version.routes[words] = record
    except BaseException:
        version.invalidate()
        raise


def install_observation(version, words, spec):
    existing = version.routes.get(words)
    if existing is not None:
        if (
            not supported_launch(spec)
            or existing.body_key != canonical_body_key(version.site, spec)
            or existing.cubin != spec.cubin
        ):
            version.invalidate()
            raise RuntimeError(
                "Triton dispatch route conflict detected, function routes cleared"
            )
        return
    _publish_record(version, words, prepare_record(version, spec))


def _replay_routes(version, old):
    """Resolve local IDs for the whole table before publishing its first route."""
    remapped = {}
    for record in old.routes.values():
        key = record.body_key
        if key in remapped:
            continue
        grid_id = version.grid_catalog.resolve_normalized(record.grid)
        resolved = version.layout_catalog.resolve(record.layout)
        if grid_id is None or resolved is None:
            return False
        if (
            grid_id != old.grid_catalog.resolve_normalized(record.grid)
            or resolved != old.layout_catalog.resolve(record.layout)
            or (
                resolved[0] == -1
                and version.layout_catalog.candidate_specs
                != old.layout_catalog.candidate_specs
            )
        ):
            payload = _launch_payload(
                version, key, record.kernel_entry, grid_id, resolved
            )
            record = replace(record, payload=payload)
        remapped[key] = record
    for words, record in old.routes.items():
        _publish_record(version, words, remapped[record.body_key])
    return True


class TridentGraphModule:
    """Imports a Torch FX graph into MLIR and executes through TVM FFI.

    Maintains a list of sub-modules, one per unique guard specialization
    encountered at call time. The dispatcher and specializations share one
    execution engine. The first candidate whose guards match executes once and
    its result or failure ends the call.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._pending_dispatch_update = None
        self._pending_fallback_error = None
        # Keep this call's engine alive through any pending commit.
        executor = self.executor
        try:
            result = executor(*args, **kwargs)
            if self._pending_fallback_error is not None:
                raise self._pending_fallback_error
            if isinstance(result, Exception):
                kind = result.get_kind()
                if kind == "GuardMiss":
                    return self.compile(*args, **kwargs)
                raise RuntimeError(f"Compiled execution failed: {kind}")
            if self._pending_dispatch_update is not None:
                self._commit_dispatch_update(*self._pending_dispatch_update)
            return result
        finally:
            self._pending_dispatch_update = None
            self._pending_fallback_error = None

    def _commit_dispatch_update(
        self, site, spec, observed_key, caller_key=None, pending_epoch=None
    ) -> None:
        """Commit completed captures against the latest live module."""
        if site.function_route_spec is not None:
            self._commit_function_route_update(
                site, spec, observed_key, caller_key, pending_epoch
            )
            return
        trial = None
        try:
            with self.ctx, ir.Location.unknown(self.ctx):
                if not site.same_semantic_epoch():
                    warnings.warn(
                        "Triton dispatch semantic epoch changed", RuntimeWarning
                    )
                    return
                host_id = site.host_id
                module = self._sub_modules[host_id]
                trial = module.operation.clone().opview
                records = apply_dispatch_update_to_trial(trial, site, spec)
                if records is None:
                    return

                trial_modules = list(self._sub_modules)
                trial_modules[host_id] = trial
                executor, function_versions, elapsed = self._compile_host_module(
                    trial_modules
                )
                self._sub_modules[host_id] = trial
                trial = None
                site.cases = records
                for version in function_versions:
                    version.site.active_function_version = version
                self._host_jit_count += 1
                self._last_host_jit_seconds = elapsed
                self.executor = executor
        except BaseException as exc:
            warnings.warn(f"Triton dispatch update discarded: {exc}", RuntimeWarning)
        finally:
            if trial is not None:
                trial.operation.erase()

    def _commit_function_route_update(
        self, site, spec, observed_key, caller_key, pending_epoch
    ):
        """Install one completed capture without rebuilding or replaying its launch."""
        version = site.active_function_version
        if version is None or version.disabled:
            return
        try:
            if (
                not site.same_semantic_epoch()
                or site.semantic_epoch() != version.semantic_epoch
            ):
                version.invalidate()
                warnings.warn(
                    "Triton dispatch semantic epoch changed; function routes cleared",
                    RuntimeWarning,
                )
                return
            if pending_epoch != version.semantic_epoch:
                return
            if observed_key is None or observed_key != caller_key:
                version.invalidate()
                warnings.warn(
                    "Triton dispatch key classification mismatch; function routes cleared",
                    RuntimeWarning,
                )
                return
            install_observation(version, observed_key, spec)
        except BaseException as exc:
            warnings.warn(f"Triton dispatch update discarded: {exc}", RuntimeWarning)

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        dynamic: bool = True,
    ) -> None:
        self._signature: Final[inspect.Signature] = inspect.signature(fn)
        self.fn: Final[Callable[..., Any]] = fn
        self.dynamic: Final[bool] = dynamic
        self.ctx: Final[ir.Context] = ir.Context()
        register_all_dialects(self.ctx)
        register_all_passes()
        self._sub_modules: list[ir.Module] = []
        self._dispatcher: Root = Root()
        self.executor: Callable[..., Any] = self.compile
        self._dispatch_sites = []
        self._host_capture_count = 0
        self._host_jit_count = 0
        self._launcher_compile_count = 0
        self._kernel_load_count = 0
        self._pending_dispatch_update = None
        self._pending_fallback_error = None

    def __name__(self) -> str:
        return self.fn.__name__

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        """Export and import one specialization, then rebuild its dispatcher."""
        index = len(self._sub_modules)

        bound: inspect.BoundArguments = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        with capture_triton_tuners():
            exported_gm, gs = torch._dynamo.export(
                self.fn,
                aten_graph=True,
                assume_static_by_default=not self.dynamic,
            )(*args, **kwargs)
        fake_args, fake_kwargs, fake_mode = _extract_fake_inputs(
            exported_gm, args, kwargs
        )
        shape_env = fake_mode.shape_env
        assert shape_env is not None, "Dynamo FakeTensorMode does not have a ShapeEnv"
        dimensions: dict[sympy.Symbol, torch.export.Dim | _DimHint] = {}
        dynamic_shapes = torch.export.ShapesCollection()

        input_values, input_structure = pytree.tree_flatten((args, kwargs))
        fake_values = input_structure.flatten_up_to((fake_args, fake_kwargs))
        for value, fake_value in zip(input_values, fake_values, strict=True):
            if not isinstance(value, torch.Tensor):
                continue
            assert isinstance(fake_value, torch.Tensor), (
                "Dynamo placeholder for a Tensor input does not contain FakeTensor metadata"
            )
            assert value.dim() == fake_value.dim(), (
                f"Dynamo FakeTensor has rank {fake_value.dim()}, but its input "
                f"has rank {value.dim()}"
            )
            shape: dict[int, torch.export.Dim | _DimHint] = {}
            for dimension_index, size in enumerate(fake_value.shape):
                if not isinstance(size, torch.SymInt):
                    continue
                expression = size.node.expr
                symbols = expression.free_symbols
                concrete_size = value.shape[dimension_index]
                if not symbols:
                    assert expression.is_Integer is True, (
                        f"Dynamo dimension {expression} is neither static nor symbolic"
                    )
                    assert operator.index(round(expression)) == concrete_size, (
                        f"Dynamo dimension {expression} does not match input size "
                        f"{concrete_size}"
                    )
                    continue
                assert len(symbols) == 1, (
                    f"cannot represent Dynamo dimension {expression} with torch.export.Dim"
                )
                [symbol] = symbols
                coefficient = expression.coeff(symbol)
                offset = expression.subs(symbol, 0)
                assert (
                    coefficient.is_Integer is True
                    and coefficient > 0
                    and offset.is_Integer is True
                    and expression == coefficient * symbol + offset
                ), (
                    f"cannot represent Dynamo dimension {expression} with torch.export.Dim"
                )
                dimension = dimensions.get(symbol)
                if dimension is None:
                    value_range = shape_env.var_to_range.get(symbol)
                    options: dict[str, int] = {}
                    if value_range is not None:
                        if value_range.lower.is_Integer is True:
                            options["min"] = operator.index(round(value_range.lower))
                        if value_range.upper.is_Integer is True:
                            options["max"] = operator.index(round(value_range.upper))
                    dimension = torch.export.Dim.AUTO(**options)
                    dimensions[symbol] = dimension
                if coefficient != 1:
                    dimension = operator.index(round(coefficient)) * dimension
                if offset != 0:
                    dimension = dimension + operator.index(round(offset))
                shape[dimension_index] = dimension
            dynamic_shapes[value] = shape
        with capture_triton_tuners():
            exported_program: torch.export.ExportedProgram = torch.export.export(
                copy.deepcopy(exported_gm),
                args,
                kwargs,
                dynamic_shapes=dynamic_shapes,
                strict=False,
            )
        warmup_values = {}

        class CaptureInterpreter(torch.fx.Interpreter):
            def run_node(interpreter, node):
                args_, kwargs_ = interpreter.fetch_args_kwargs_from_env(node)
                result = super().run_node(node)
                if getattr(node.target, "__name__", "") in (
                    "triton_kernel_wrapper_functional",
                    "triton_kernel_wrapper_mutation",
                ):
                    values = dict(kwargs_["kwargs"])
                    if isinstance(result, dict):
                        values.update(result)
                    warmup_values[node.name] = values
                return result

        warmup_result = CaptureInterpreter(exported_program.module()).run(
            *pytree.tree_leaves(exported_program.example_inputs)
        )
        self._host_capture_count += 1

        self._output_spec: pytree.TreeSpec = pytree.tree_structure(warmup_result)

        importer = TridentFxImporter(
            context=self.ctx,
            specialization_id=index,
            owner=self,
            warmup_values=warmup_values,
        )
        main_func_name = f"main_{index}"

        # Describe original parameters and execution-local FX input bindings.
        with self.ctx:
            input_specs = exported_program.graph_signature.input_specs
            exported_input_values = pytree.tree_leaves(exported_program.example_inputs)
            assert len(input_specs) == len(exported_input_values), (
                f"ExportedProgram input specs do not match flattened exported inputs: got {len(input_specs)} specs and {len(exported_input_values)} values"
            )

            exported_args, exported_kwargs = exported_program.example_inputs
            exported_bound: inspect.BoundArguments = self._signature.bind(
                *exported_args, **exported_kwargs
            )
            positional_names: list[str] = [
                name
                for name, parameter in self._signature.parameters.items()
                if parameter.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            assert len(exported_args) <= len(positional_names), (
                "variadic positional inputs are unsupported"
            )
            # Traverse in export order; dispatch parameters retain signature order.
            provided_names: list[str] = [
                *islice(positional_names, len(exported_args)),
                *exported_kwargs,
            ]
            input_spec_iter = iter(input_specs)
            producers: dict[str, torch.fx.Node] = {
                node.name: node for node in exported_program.graph.nodes
            }
            input_paths: dict[str, list[int | str]] = {}

            def build_type(value: Any, input_path: list[int | str]) -> ir.Type:
                if isinstance(value, (torch.device, torch.dtype)):
                    return value_type(value)
                if isinstance(value, (list, tuple)):
                    child_types: list[ir.Type] = [
                        build_type(child, [*input_path, index])
                        for index, child in enumerate(value)
                    ]
                    return (
                        tvm_ffi.api.TupleType.get(child_types)
                        if isinstance(value, tuple)
                        else array_type(child_types)
                    )
                assert pytree.tree_structure(value).is_leaf(), (
                    f"unsupported input container: {type(value)}"
                )
                input_spec = next(input_spec_iter)
                if input_spec.kind == InputKind.USER_INPUT and isinstance(
                    input_spec.arg,
                    (SymBoolArgument, SymFloatArgument, SymIntArgument, TensorArgument),
                ):
                    input_paths[input_spec.arg.name] = input_path
                    return value_type(producers[input_spec.arg.name].meta["val"])
                return value_type(value)

            input_types: dict[str, ir.Type] = {
                name: build_type(exported_bound.arguments[name], [name])
                for name in provided_names
            }
            input_types = {
                name: input_types[name] if name in input_types else value_type(value)
                for name, value in bound.arguments.items()
            }
        importer.import_program(
            exported_program,
            func_name=main_func_name,
            input_types=input_types,
            input_paths=input_paths,
        )
        warmup_values.clear()
        for site in self._dispatch_sites:
            tuner = site.source_tuner
            for name, empty in (
                ("nargs", None),
                ("_last_benchmark_args", ()),
                ("_last_benchmark_meta", {}),
            ):
                if tuner is not None and hasattr(tuner, name):
                    setattr(tuner, name, empty)
        torch._dynamo.reset()
        self._dispatcher.add(parse_guards(gs), input_types, main_func_name)
        self._sub_modules.append(importer.module)
        self.stub_compile()
        gc.collect()
        return warmup_result

    def _compile_host_module(self, modules):
        """Compile a snapshot without publishing it to callers."""
        started = time.perf_counter()
        try:
            fn_file = inspect.getfile(self.fn)
            _, fn_line = inspect.getsourcelines(self.fn)
        except (OSError, TypeError):
            loc = ir.Location.unknown(self.ctx)
        else:
            loc = ir.Location.file(fn_file, fn_line, col=0, context=self.ctx)
        combined = ir.Module.create(loc=loc)
        seen_binaries: dict[str, str] = {}
        for sub_mod in modules:
            with self.ctx, sub_mod.operation.location:
                for name in sub_mod.operation.attributes:
                    if (
                        name not in combined.operation.attributes
                        and not name.startswith("sym_name")
                    ):
                        combined.operation.attributes[name] = (
                            sub_mod.operation.attributes[name]
                        )
                clone = sub_mod.operation.clone()
                try:
                    for op in list(clone.opview.body.operations):
                        if isinstance(op, gpu.BinaryOp):
                            name = op.sym_name.value
                            definition = str(op.operation)
                            if name in seen_binaries:
                                if seen_binaries[name] != definition:
                                    raise ValueError(
                                        f"conflicting gpu.binary definitions for @{name}"
                                    )
                                op.operation.erase()
                            else:
                                seen_binaries[name] = definition
                    transform.interpreter.copy_symbols_and_merge_into(
                        combined.operation, clone
                    )
                finally:
                    clone.erase()

        self._build_dispatcher(combined)
        with self.ctx:
            passmanager.PassManager.parse(
                "builtin.module(trident-lowering-pipeline)"
            ).run(combined.operation)

        engine = ExecutionEngine(
            combined, opt_level=3, shared_libs=find_runtime_libraries()
        )
        clearers = []
        function_versions = []
        functions = []
        try:
            engine.initialize()
            for site in self._dispatch_sites:
                route = getattr(site, "function_route_spec", None)
                if route is None or site.host_id >= len(modules):
                    continue
                functions = []
                for symbol in (route.install_symbol, route.clear_symbol):
                    pointer = engine.raw_lookup(f"__tvm_ffi_{symbol}")
                    if not pointer:
                        raise RuntimeError(
                            f"Function route packed symbol not found: {symbol}"
                        )
                    functions.append(
                        runtime.Function.__from_mlir_packed_safe_call__(
                            pointer, keep_alive_object=engine
                        )
                    )
                installer, clearer = functions
                clearers.append(clearer)
                version = FunctionRouteVersion(
                    site=site,
                    engine=engine,
                    installer=installer,
                    clearer=clearer,
                    semantic_epoch=site.semantic_epoch(),
                )
                function_versions.append(version)
                old = site.active_function_version
                if not eligible(site):
                    version.disabled = True
                    continue
                if (
                    old is not None
                    and old.semantic_epoch == version.semantic_epoch
                    and old.schema == version.schema
                    and old.device == version.device
                    and old.layout_catalog.arity == version.layout_catalog.arity
                    and old.route_spec.fields == route.fields
                    and old.route_spec.residual_key == route.residual_key
                ):
                    version.disabled = old.disabled
                    if old.disabled or _replay_routes(version, old):
                        continue
                install_observation(version, site.seed_key, site.seed_spec)

            symbol = f"__tvm_ffi_{self.fn.__name__}"
            ptr = engine.raw_lookup(symbol)
            if not ptr:
                raise RuntimeError(f"symbol not found: {symbol}")
            fn = runtime.Function.__from_mlir_packed_safe_call__(
                ptr, keep_alive_object=engine
            )

            def invoke(*values: Any) -> Any:
                result = _map_containers(
                    fn(
                        *(
                            _map_containers(
                                value,
                                lambda leaf: (
                                    runtime.device(f"{leaf}")
                                    if isinstance(leaf, torch.device)
                                    else runtime.convert(leaf)
                                    if isinstance(leaf, torch.dtype)
                                    else leaf
                                ),
                            )
                            for value in values
                        )
                    ),
                    lambda leaf: (
                        torch.from_dlpack(leaf)
                        if isinstance(leaf, runtime.Tensor)
                        else leaf
                    ),
                )
                if isinstance(result, Exception):
                    kind = result.get_kind()
                    if self._pending_fallback_error is not None:
                        return result
                    if kind != "GuardMiss":
                        raise RuntimeError(f"Compiled execution failed: {kind}")
                    return result
                count = self._output_spec.num_leaves
                leaves: list[Any] = (
                    [] if count == 0 else [result] if count == 1 else list(result)
                )
                return pytree.tree_unflatten(leaves, self._output_spec)

            executor = runtime_utils.kwargs_wrapper.make_kwargs_wrapper_from_signature(
                invoke, self._signature
            )
            return executor, function_versions, time.perf_counter() - started
        except BaseException as exc:
            # Release native and Python references even if the traceback survives.
            traceback.clear_frames(exc.__traceback__)
            for clearer in clearers:
                try:
                    clearer()
                except BaseException:
                    pass
            for version in function_versions:
                version.routes.clear()
                version.bodies.clear()
                version.resources.clear()
                version.resource_cubins.clear()
            function_versions.clear()
            clearers.clear()
            functions.clear()
            fn = version = installer = clearer = engine = None
            raise

    def stub_compile(self, modules=None) -> Callable[..., Any]:
        executor, function_versions, elapsed = self._compile_host_module(
            self._sub_modules if modules is None else modules
        )
        if modules is None:
            for version in function_versions:
                version.site.active_function_version = version
            self._host_jit_count += 1
            self._last_host_jit_seconds = elapsed
            self.executor = executor
        return executor

    def _build_dispatcher(self, combined: ir.Module) -> None:
        """Generate the ordered guard tree directly as an execute-region CFG."""
        with self.ctx, combined.operation.location, ir.InsertionPoint(combined.body):
            any_type = tvm_ffi.api.AnyType.get()
            parameter_types: list[ir.Type] = [tvm_ffi.abi.PackArgumentsType.get()]
            dispatcher = tvm_ffi.api.PackFuncOp(
                self.fn.__name__,
                ir.TypeAttr.get(ir.FunctionType.get(parameter_types, [any_type])),
            )
            entry = dispatcher.add_entry_block()
            with ir.InsertionPoint(entry):
                [arguments] = entry.arguments
                success, payload = self._dispatcher.build(Scope(arguments))
                tvm_ffi.api.return_(success, payload)
