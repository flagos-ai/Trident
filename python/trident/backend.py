# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import contextlib
import copy
import functools
import gc
import inspect
import operator
import threading
import time
import traceback
import warnings
import weakref
from collections.abc import Callable, Iterator
from itertools import islice
from typing import TYPE_CHECKING, Any, Final
from unittest.mock import patch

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
from trident.core.dialects import tvm_ffi
from trident.core.dialects.transform import interpreter as transform_interpreter
from trident.core.execution_engine import ExecutionEngine
from trident.ffi import Exception
from trident.utils.runtime import (
    configure_gpu_runtime,
    find_runtime_libraries,
    kernel_arch_id,
    torch_device_for_abi,
)
from trident.utils.types import array_type, value_type

from . import pytree as _pytree  # noqa: F401 - Register scalar nodes before export.
from .guards import parse_guards
from .guards.scope import Scope
from .guards.tree import Root
from .importer import TridentFxImporter
from .triton_dispatch import (
    _effective_cluster,
    capture_triton_tuners,
    KernelRecord,
    launch_kind,
    make_launch_layout,
    supported_launch,
    eligible,
    FunctionRouteVersion,
    RouteUpdate,
)

if TYPE_CHECKING:
    from torch.export.dynamic_shapes import _DimHint

_compilation_state = threading.local()


def _compilation_depth() -> int:
    return int(getattr(_compilation_state, "depth", 0))


@contextlib.contextmanager
def _compiling() -> Iterator[None]:
    _compilation_state.depth = _compilation_depth() + 1
    try:
        yield
    finally:
        depth = _compilation_depth() - 1
        if depth:
            _compilation_state.depth = depth
        else:
            delattr(_compilation_state, "depth")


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


def _launch_payload(site, spec, entry, grid_id, resolved):
    abi_id, slots = resolved
    extra = (slots, len(site.layout_catalog.candidate_specs)) if abi_id == -1 else ()
    return runtime.get_global_func("trident.runtime.make_launch_record")(
        entry,
        grid_id,
        abi_id,
        spec.block,
        _effective_cluster(spec),
        spec.shared,
        launch_kind(spec),
        *extra,
    )


def _bind_packed(engine, symbol):
    pointer = engine.raw_lookup(f"__tvm_ffi_{symbol}")
    if not pointer:
        raise RuntimeError(f"Function route packed symbol not found: {symbol}")
    return runtime.Function.__from_mlir_packed_safe_call__(
        pointer, keep_alive_object=engine
    )


def prepare_record(version, spec):
    """Prepare a launch without publishing any ownership in the route version."""
    site = version.site
    if site.arg_schema != version.schema or site.device != version.device:
        raise ValueError("Triton dispatch schema or device changed")
    if (
        not supported_launch(spec)
        or len(spec.specializations) != site.layout_catalog.arity
    ):
        raise ValueError("Unsupported Triton launch metadata")
    try:
        grid_id = site.grids.index(spec.grid)
    except ValueError:
        raise ValueError("Unknown Triton dispatch grid") from None
    layout = make_launch_layout(site, spec)
    resolved = site.layout_catalog.resolve(layout)
    if resolved is None:
        raise ValueError("Unsupported Triton launch layout")

    key = spec.body_key(site)
    record = version.bodies.get(key)
    if record is not None:
        return record

    resource = spec.resource_key(site.device)
    entry = version.resources.get(resource)
    if entry is None:
        entry = version.loader(
            spec.binary, spec.kernel_name, site.device, kernel_arch_id(spec.arch)
        )
        site.kernel_load_count += 1
        owner = site.owner()
        if owner is not None:
            owner._kernel_load_count += 1
            owner._sync_public_surfaces()
    payload = _launch_payload(site, spec, entry, grid_id, resolved)
    return KernelRecord(spec, payload, layout, entry)


def _publish_record(version, words, record):
    try:
        result = _install_function_route(version.installer, words, record.payload)
        if result is not None:
            raise RuntimeError(f"Triton function installer failed: {result}")
    except BaseException as exc:
        # A route map conflict clears the native table, unlike other install errors.
        if "trident route map conflict for key" in str(exc):
            version.invalidate()
        raise
    try:
        version.resources[record.spec.resource_key(version.device)] = (
            record.kernel_entry
        )
        version.bodies[record.spec.body_key(version.site)] = record
        version.routes[words] = record
    except BaseException:
        version.invalidate()
        raise


def install_observation(version, words, spec):
    existing = version.routes.get(words)
    if existing is not None:
        if not supported_launch(spec) or existing.spec.body_key(
            version.site
        ) != spec.body_key(version.site):
            version.invalidate()
            raise RuntimeError(
                "Triton dispatch route conflict detected, function routes cleared"
            )
        return
    _publish_record(version, words, prepare_record(version, spec))


class TridentGraphModule:
    """Imports a Torch FX graph into MLIR and executes through TVM FFI.

    Maintains a list of sub-modules, one per unique guard specialization
    encountered at call time. The dispatcher and specializations share one
    execution engine. The first candidate whose guards match executes once and
    its result or failure ends the call.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _compilation_depth():
            return self.fn(*args, **kwargs)
        self._pending_dispatch_update = None
        self._pending_fallback_error = None
        # Keep this call's engine alive through any pending commit.
        executor = self.executor
        try:
            result = executor(*args, **kwargs)
            if self._pending_fallback_error is not None:
                raise self._pending_fallback_error
            if isinstance(result, Exception):
                # invoke only forwards GuardMiss for recompilation.
                return self.compile(*args, **kwargs)
            if self._pending_dispatch_update is not None:
                self._commit_function_route_update(self._pending_dispatch_update)
            return result
        finally:
            self._pending_dispatch_update = None
            self._pending_fallback_error = None

    def _commit_function_route_update(self, update: RouteUpdate):
        """Install one completed capture without rebuilding or replaying its launch."""
        version = update.version
        site = version.site
        if version is not site.active_function_version or version.disabled:
            return
        try:
            if not site.is_eligible_on_current_device():
                version.invalidate()
                warnings.warn(
                    "Triton dispatch site no longer eligible on current device; "
                    "function routes cleared",
                    RuntimeWarning,
                )
                return
            if update.observed_key is None or update.observed_key != update.caller_key:
                version.invalidate()
                warnings.warn(
                    "Triton dispatch key classification mismatch; function routes cleared",
                    RuntimeWarning,
                )
                return
            install_observation(version, update.observed_key, update.spec)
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
        functools.update_wrapper(self, fn, updated=())
        self.dynamic: Final[bool] = dynamic
        self.ctx: Final[ir.Context] = ir.Context()
        register_all_dialects(self.ctx)
        register_all_passes()
        self._sub_modules: list[ir.Module] = []
        self._dispatcher: Root = Root()
        self._output_spec: pytree.TreeSpec | None = None
        self.executor: Callable[..., Any] = self.compile
        self._dispatch_sites = []
        self._host_capture_count = 0
        self._host_jit_count = 0
        self._kernel_load_count = 0
        self._pending_dispatch_update = None
        self._pending_fallback_error = None
        self._public_surfaces: list[weakref.ref[Any]] = []

    def _attach_public_surface(self, surface: Any) -> None:
        self._public_surfaces.append(weakref.ref(surface))
        self._sync_public_surfaces()

    def _sync_public_surfaces(self) -> None:
        alive: list[weakref.ref[Any]] = []
        for ref in self._public_surfaces:
            surface = ref()
            if surface is None:
                continue
            surface._host_capture_count = self._host_capture_count
            surface._host_jit_count = self._host_jit_count
            surface._kernel_load_count = self._kernel_load_count
            alive.append(ref)
        self._public_surfaces = alive

    def _pack_user_output(self, result: Any) -> Any:
        assert self._output_spec is not None
        count = self._output_spec.num_leaves
        if count == 0:
            leaves: list[Any] = []
        elif count == 1:
            leaves = [result]
        elif isinstance(result, (list, tuple)):
            leaves = list(result)
        else:
            leaves = pytree.tree_leaves(result)
        return pytree.tree_unflatten(leaves, self._output_spec)

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        """Export and import one specialization, then rebuild its dispatcher."""
        if _compilation_depth():
            return self.fn(*args, **kwargs)
        with _compiling():
            return self._compile_specialization(*args, **kwargs)

    def _compile_specialization(self, *args: Any, **kwargs: Any) -> Any:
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
                target_name = getattr(node.target, "__name__", "")
                if target_name in (
                    "triton_kernel_wrapper_functional",
                    "triton_kernel_wrapper_mutation",
                ):
                    from torch._higher_order_ops.triton_kernel_wrap import (
                        kernel_side_table,
                    )
                    from triton.runtime import autotuner

                    kernel = kernel_side_table.get_kernel(kwargs_["kernel_idx"])
                    if isinstance(kernel, autotuner.Autotuner):
                        # Cached configs and shape-adjusted configs can be absent
                        # from the grid candidates Dynamo captured for this HOP.
                        # Use this launch's captured candidates during warmup only.
                        saved_cache = kernel.cache
                        kernel.cache = {}
                        try:
                            if hasattr(autotuner, "auto_adjust_block_sizes"):
                                with patch.object(
                                    autotuner,
                                    "auto_adjust_block_sizes",
                                    lambda *args, **kwargs: None,
                                ):
                                    result = super().run_node(node)
                            else:
                                result = super().run_node(node)
                        finally:
                            kernel.cache = saved_cache
                    else:
                        result = super().run_node(node)
                else:
                    result = super().run_node(node)
                if target_name in (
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
        self._sync_public_surfaces()
        self._output_spec = exported_program.call_spec.out_spec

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
        guards = {
            code.key: code
            for code in (*parse_guards(gs), *importer.specialization_guards)
        }
        self._dispatcher.add(
            tuple(sorted(guards.values(), key=lambda code: code.priority)),
            input_types,
            main_func_name,
        )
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
            fn_file = "<trident-codegen>"
            fn_line = 1
        combined: ir.Module = ir.Module.create(
            loc=ir.Location.file(fn_file, fn_line, col=0, context=self.ctx)
        )
        for sub_mod in modules:
            with self.ctx, sub_mod.operation.location:
                source_attributes = sub_mod.operation.attributes
                for attribute in source_attributes:
                    name = (
                        attribute if isinstance(attribute, str) else str(attribute.name)
                    )
                    if (
                        name not in combined.operation.attributes
                        and not name.startswith("sym_name")
                    ):
                        combined.operation.attributes[name] = source_attributes[name]
                clone = sub_mod.operation.clone()
                try:
                    transform_interpreter.copy_symbols_and_merge_into(
                        combined.operation, clone
                    )
                finally:
                    clone.erase()

        self._build_dispatcher(combined)
        with self.ctx:
            if self._dispatch_sites:
                configure_gpu_runtime(combined)
            passmanager.PassManager.parse(
                "builtin.module(trident-lowering-pipeline)"
            ).run(combined.operation)

        engine = ExecutionEngine(
            combined, opt_level=3, shared_libs=find_runtime_libraries()
        )
        clearers = []
        function_versions = []
        loader = None
        try:
            engine.initialize()
            for site in self._dispatch_sites:
                route = getattr(site, "function_route_spec", None)
                if route is None or site.host_id >= len(modules):
                    continue
                if loader is None:
                    loader = _bind_packed(engine, "__trident_load_kernel")
                installer = _bind_packed(engine, route.install_symbol)
                clearer = _bind_packed(engine, route.clear_symbol)
                clearers.append(clearer)
                version = FunctionRouteVersion(
                    site=site,
                    engine=engine,
                    installer=installer,
                    clearer=clearer,
                    loader=loader,
                )
                function_versions.append(version)
                old = site.active_function_version
                if not eligible(site) or (old is not None and old.disabled):
                    version.disabled = True
                elif old is None:
                    install_observation(version, site.seed_key, site.seed_spec)
                elif old.device != version.device or old.schema != version.schema:
                    raise ValueError("Triton dispatch schema or device changed")
                else:
                    # Recompilation clones this site's IR, including grid and ABI IDs.
                    # Only the engine's native route map needs repopulating.
                    for words, record in old.routes.items():
                        _publish_record(version, words, record)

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
                                    torch_device_for_abi(leaf)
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
                if self._pending_fallback_error is not None:
                    return result
                if isinstance(result, Exception):
                    kind = result.get_kind()
                    if kind != "GuardMiss":
                        raise RuntimeError(f"Compiled execution failed: {kind}")
                    return result
                return self._pack_user_output(result)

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
            function_versions.clear()
            clearers.clear()
            fn = version = loader = installer = clearer = engine = None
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
            self._sync_public_surfaces()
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
