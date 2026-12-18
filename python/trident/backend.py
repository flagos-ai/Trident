# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import copy
import ctypes
import gc
import inspect
import operator
import re
import time
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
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
from trident.core.dialects import gpu, llvm, transform, tvm_ffi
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
    compile_launcher,
    FunctionRouteVersion,
    route_map_lookup,
    route_map_insert,
    route_map_erase,
    route_map_clear,
    route_map_copy,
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


@dataclass
class _CompiledSubModule:
    module: Any
    engine: ExecutionEngine | None
    symbols: dict[str, int]
    route_ptrs: dict[str, int] = field(default_factory=dict)
    function_installers: dict[str, tuple[runtime.Function, runtime.Function]] = field(
        default_factory=dict
    )
    function_versions: list[FunctionRouteVersion] = field(default_factory=list)


@dataclass
class _DispatcherState:
    engine: ExecutionEngine
    needed_symbols: tuple[str, ...]
    slot_cells: dict[str, ctypes.c_void_p]
    active_engines: list[ExecutionEngine | None]
    executor: Callable[..., Any]
    retired_resources: list[Any] = field(default_factory=list)
    readers_lock: threading.Lock = field(default_factory=threading.Lock)
    active_readers: list[int] = field(default_factory=lambda: [0])


class TridentGraphModule:
    """Imports a Torch FX graph into MLIR and executes through TVM FFI.

    Maintains a list of sub-modules, one per unique guard specialization
    encountered at call time. Each sub-module has its own execution engine;
    a TVM FFI dispatcher calls them through replaceable function-pointer slots. The first candidate whose guards match executes exactly once;
    its result or failure ends the call.
    """

    @property
    def _pending_dispatch_update(self):
        return getattr(self._dispatch_call_state, "update", None)

    @_pending_dispatch_update.setter
    def _pending_dispatch_update(self, value):
        self._dispatch_call_state.update = value

    @property
    def _pending_fallback_error(self):
        return getattr(self._dispatch_call_state, "error", None)

    @_pending_fallback_error.setter
    def _pending_fallback_error(self, value):
        self._dispatch_call_state.error = value

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self._pending_dispatch_update = None
        self._pending_fallback_error = None
        # A writer may publish a new Host while native execution releases the
        # GIL. Keep this call's versions alive through its pending-map commit.
        with self._dispatch_update_lock:
            executor = self.executor
            active_hosts = tuple(self._compiled_sub_modules)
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
            del active_hosts

    def _commit_dispatch_update(
        self, site, spec, observed_key, caller_key=None, pending_epoch=None
    ) -> None:
        with self._dispatch_update_lock:
            self._commit_dispatch_update_locked(
                site, spec, observed_key, caller_key, pending_epoch
            )

    def _commit_dispatch_update_locked(
        self, site, spec, observed_key, caller_key=None, pending_epoch=None
    ) -> None:
        """Commit completed captures against the latest live module under its writer lock."""
        if getattr(site, "function_route_spec", None) is not None:
            self._commit_function_route_update(
                site, spec, observed_key, caller_key, pending_epoch
            )
            return
        trial = None
        snapshot = None
        try:
            with self._dispatch_update_lock, site.lock:
                current_ptr = site.active_route_ptr
                if not site.same_semantic_epoch():
                    if current_ptr:
                        status = route_map_clear(current_ptr)
                        if status != 0:
                            raise RuntimeError(f"route_map_clear failed: {status}")
                    site.route_map.clear()
                    site.route_clauses.clear()
                    warnings.warn(
                        "Triton dispatch semantic epoch changed; route coverage invalidated",
                        RuntimeWarning,
                    )
                    return
                routed_slot = (
                    site.route_spec is not None
                    and observed_key is not None
                    and bool(current_ptr)
                )
                if routed_slot:
                    existing = route_map_lookup(current_ptr, observed_key)
                    cid = site.equivalence_to_case_id.get(spec.equivalence_key)
                    if existing < 0:
                        warnings.warn(
                            f"Triton dispatch route_map_lookup failed: {existing}",
                            RuntimeWarning,
                        )
                        return
                    if existing > 0:
                        if existing == cid:
                            return
                        status = 1
                    elif cid is not None:
                        status = route_map_insert(current_ptr, observed_key, cid)
                        if status == 0:
                            site.route_map[observed_key] = cid
                            site.route_clauses[observed_key] = (
                                spec.tuner_guard,
                                spec.specializations,
                            )
                            site.route_update_count += 1
                            return
                    else:
                        status = None
                    if status is not None:
                        if status == 1:
                            route_map_erase(current_ptr, observed_key)
                            site.route_map.pop(observed_key, None)
                            site.route_clauses.pop(observed_key, None)
                            warnings.warn(
                                "Triton dispatch route conflict detected; route invalidated",
                                RuntimeWarning,
                            )
                        else:
                            warnings.warn(
                                f"Triton dispatch route_map_insert failed: {status}",
                                RuntimeWarning,
                            )
                        return
                # Pin the old engine until the copy, insert and slot publication finish.
                old_entry = self._compiled_sub_modules[site.host_id]
                with self.ctx, ir.Location.unknown(self.ctx):
                    trial = self._sub_modules[site.host_id].operation.clone().opview
                    update = apply_dispatch_update_to_trial(
                        trial, site, spec, routed_slot=routed_slot
                    )
                    if update is None:
                        trial.operation.erase()
                        trial = None
                        return
                    records, case_ids, new_cid = update
                    migrated = dict(site.route_map)
                    clauses = dict(site.route_clauses)
                    copy_from, initial_data = self._collect_route_seed_for_host(
                        site.host_id
                    )
                    if routed_slot:
                        name = site.route_spec.site
                        initial_data.setdefault(name, {})[observed_key] = new_cid
                        migrated[observed_key] = new_cid
                        clauses[observed_key] = (spec.tuner_guard, spec.specializations)
                    equivalences = {
                        record.equivalence_key: cid
                        for record, cid in zip(records, case_ids, strict=True)
                    }
                    state = self._dispatcher_state
                    snapshot = (
                        self._sub_modules[site.host_id],
                        self._compiled_sub_modules,
                        state,
                        list(state.active_engines) if state else None,
                        {sym: cell.value for sym, cell in state.slot_cells.items()}
                        if state
                        else {},
                        self.executor,
                        self._host_jit_count,
                        getattr(self, "_last_host_jit_seconds", None),
                        site.cases,
                        site.case_ids,
                        site.equivalence_to_case_id,
                        site.route_map,
                        site.route_clauses,
                        [
                            (candidate, candidate.active_route_ptr)
                            for candidate in self._dispatch_sites
                            if candidate.host_id == site.host_id
                        ],
                    )
                    executor = self.stub_compile_with_replacement(
                        site.host_id,
                        trial,
                        route_copy_from=copy_from,
                        route_initial_data=initial_data,
                    )
                    published_trial = trial
                    self._sub_modules[site.host_id] = published_trial
                    trial = None
                    site.cases = records
                    site.case_ids = case_ids
                    site.equivalence_to_case_id = equivalences
                    site.route_map = migrated
                    site.route_clauses = clauses
                    self._bind_active_route_ptrs(site.host_id)
                    self.executor = executor
                    del old_entry
        except BaseException as exc:
            if snapshot is not None:
                with self._dispatch_update_lock:
                    (
                        old_module,
                        old_entries,
                        old_state,
                        roots,
                        slots,
                        old_executor,
                        old_count,
                        old_elapsed,
                        cases,
                        ids,
                        equivalences,
                        routes,
                        clauses,
                        bindings,
                    ) = snapshot
                    if old_state is not None:
                        retired = list(old_state.active_engines)
                        old_state.active_engines[:] = roots
                        for sym, pointer in slots.items():
                            old_state.slot_cells[sym].value = pointer
                        with old_state.readers_lock:
                            if old_state.active_readers[0] > 0:
                                old_state.retired_resources.extend(retired)
                            elif old_state.retired_resources:
                                old_state.retired_resources.clear()
                    self._sub_modules[site.host_id] = old_module
                    self._compiled_sub_modules = old_entries
                    self._dispatcher_state = old_state
                    self.executor = old_executor
                    self._host_jit_count = old_count
                    if old_elapsed is not None:
                        self._last_host_jit_seconds = old_elapsed
                    site.cases, site.case_ids = cases, ids
                    site.equivalence_to_case_id = equivalences
                    site.route_map, site.route_clauses = routes, clauses
                    for candidate, pointer in bindings:
                        candidate.active_route_ptr = pointer
            if trial is not None:
                trial.operation.erase()
            warnings.warn(f"Triton dispatch update discarded: {exc}", RuntimeWarning)

    def _commit_function_route_update(
        self, site, spec, observed_key, caller_key, pending_epoch
    ):
        """Install one completed capture without rebuilding or replaying its launch."""
        with site.lock:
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
                        "Triton dispatch semantic epoch changed; route map cleared",
                        RuntimeWarning,
                    )
                    return
                if pending_epoch != version.semantic_epoch:
                    return
                if observed_key is None or observed_key != caller_key:
                    version.invalidate()
                    warnings.warn(
                        "Triton dispatch key classification mismatch; route map cleared",
                        RuntimeWarning,
                    )
                    return
                body_key = canonical_body_key(site, spec)
                existing = version.routes.get(observed_key)
                if existing is not None:
                    if (
                        existing.body_key != body_key
                        or existing.cubin != spec.cubin
                        or not existing.spec_body_matches(spec)
                    ):
                        version.invalidate()
                        warnings.warn(
                            "Triton dispatch route conflict detected; route map cleared",
                            RuntimeWarning,
                        )
                    return
                record = version.bodies.get(body_key)
                if record is not None and (
                    record.cubin != spec.cubin or not record.spec_body_matches(spec)
                ):
                    raise RuntimeError("Triton dispatch launcher body collision")
                if record is None:
                    record = compile_launcher(site, spec)
                result = version.installer(observed_key, record.fn)
                if result is not None:
                    raise RuntimeError(f"Triton function installer failed: {result}")
                version.bodies[body_key] = record
                version.routes[observed_key] = record
                site.route_update_count += 1
            except BaseException as exc:
                warnings.warn(
                    f"Triton dispatch update discarded: {exc}", RuntimeWarning
                )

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
        self._compiled_sub_modules: list[_CompiledSubModule] = []
        self._dispatcher_state: _DispatcherState | None = None
        self._dispatcher_compile_count = 0
        self._sub_module_compile_count = 0
        self._dispatcher: Root = Root()
        self.executor: Callable[..., Any] = self.compile
        self._dispatch_sites = []
        self._host_capture_count = 0
        self._host_jit_count = 0
        self._launcher_compile_count = 0
        self._dispatch_update_lock = threading.RLock()
        self._dispatch_call_state = threading.local()
        self._pending_dispatch_update = None
        self._pending_fallback_error = None

    def __name__(self) -> str:
        return self.fn.__name__

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        with self._dispatch_update_lock:
            return self._compile_locked(*args, **kwargs)

    def _compile_locked(self, *args: Any, **kwargs: Any) -> Any:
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
        self.executor = self._compile_incremental()
        self._bind_active_route_ptrs()
        gc.collect()
        return warmup_result

    def _exported_symbols(self, sub_mod, needed_symbols) -> list[str]:
        needed = set(needed_symbols)
        return [
            op.sym_name.value
            for op in sub_mod.body.operations
            if isinstance(op, (tvm_ffi.api.FuncOp, tvm_ffi.api.PackFuncOp))
            and op.sym_name.value in needed
        ]

    def _compile_sub_module(
        self, sub_mod, needed_symbols, route_initial_data=None, route_copy_from=None
    ) -> _CompiledSubModule:
        exported = self._exported_symbols(sub_mod, needed_symbols)
        with self.ctx, sub_mod.operation.location:
            isolated = ir.Module.create()
            for attr_name in sub_mod.operation.attributes:
                if not attr_name.startswith("sym_name"):
                    isolated.operation.attributes[attr_name] = (
                        sub_mod.operation.attributes[attr_name]
                    )
            clone = sub_mod.operation.clone().opview
            try:
                seen_binaries = set()
                for op in list(clone.body.operations):
                    if isinstance(op, gpu.BinaryOp):
                        name = op.sym_name.value
                        if name in seen_binaries:
                            op.operation.erase()
                        else:
                            seen_binaries.add(name)
                    if (
                        hasattr(op, "sym_name")
                        and op.sym_name.value in exported
                        and "sym_visibility" in op.attributes
                    ):
                        del op.attributes["sym_visibility"]
                transform.interpreter.copy_symbols_and_merge_into(
                    isolated.operation, clone.operation
                )
            finally:
                clone.operation.erase()
            route_sites = {}

            def collect_route(op):
                if (
                    op.name == "tvm_ffi_api.triton_dispatch"
                    and "routeMap" in op.attributes
                ):
                    attr = str(op.attributes["routeMap"])
                    match = re.search(r'site\s*=\s*"([A-Za-z_0-9]+)"', attr)
                    if match is None:
                        raise ValueError(f"Invalid route map attribute: {attr}")
                    route_sites[match.group(1)] = set(op.opview.caseIds)
                return ir.WalkResult.ADVANCE

            isolated.operation.walk(collect_route)
            passmanager.PassManager.parse(
                "builtin.module(trident-lowering-pipeline)"
            ).run(isolated.operation)
            ptr_ty = ir.Type.parse("!llvm.ptr")
            with ir.InsertionPoint(isolated.body):
                for sym in exported:
                    getter = llvm.LLVMFuncOp(
                        f"__trident_addr_{sym}",
                        ir.TypeAttr.get(ir.Type.parse("!llvm.func<ptr ()>")),
                    )
                    block = getter.body.blocks.append()
                    with ir.InsertionPoint(block):
                        address = llvm.AddressOfOp(ptr_ty, f"__tvm_ffi_{sym}")
                        llvm.return_(arg=address.result)
            engine = ExecutionEngine(
                isolated, opt_level=3, shared_libs=find_runtime_libraries()
            )
            function_installers = {}
            function_versions = []
            route_ptrs = {}
            functions = []
            try:
                engine.initialize()
                for site in self._dispatch_sites:
                    route = getattr(site, "function_route_spec", None)
                    if route is None or f"main_{site.host_id}" not in exported:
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
                    function_installers[route.site] = (installer, clearer)
                    version = FunctionRouteVersion(
                        site=site,
                        engine=engine,
                        installer=installer,
                        clearer=clearer,
                        semantic_epoch=site.semantic_epoch(),
                    )
                    function_versions.append(version)
                    old = site.active_function_version
                    if (
                        old is not None
                        and old.semantic_epoch == version.semantic_epoch
                        and old.schema == site.arg_schema
                    ):
                        version.disabled = old.disabled
                        records = () if old.disabled else old.routes.items()
                    else:
                        record = compile_launcher(site, site.seed_spec)
                        records = [(site.seed_key, record)]
                    for key, record in records:
                        result = installer(key, record.fn)
                        if result is not None:
                            raise RuntimeError(
                                f"Function route seed installer failed: {result}"
                            )
                        version.routes[key] = record
                        version.bodies[record.body_key] = record
                for name, valid_cids in route_sites.items():
                    getter = engine.raw_lookup(f"__trident_get_routes_{name}")
                    if not getter:
                        raise RuntimeError(
                            f"route map getter not found for site {name}"
                        )
                    out = ctypes.c_void_p(0)
                    ptrs = (ctypes.c_void_p * 1)(ctypes.addressof(out))
                    ctypes.CFUNCTYPE(None, ctypes.c_void_p)(getter)(ptrs)
                    holder_ptr = int(out.value or 0)
                    if holder_ptr == 0:
                        raise RuntimeError(f"route map ctor failed for site {name}")
                    route_ptrs[name] = holder_ptr
                    if route_copy_from and route_copy_from.get(name):
                        status = route_map_copy(holder_ptr, route_copy_from[name])
                        if status != 0:
                            raise RuntimeError(
                                f"route_map_copy failed with status {status}"
                            )
                    for key, cid in (route_initial_data or {}).get(name, {}).items():
                        if valid_cids and cid not in valid_cids:
                            raise RuntimeError(
                                f"case_id {cid} not present in compiled module for site {name}"
                            )
                        status = route_map_insert(holder_ptr, key, cid)
                        if status != 0:
                            raise RuntimeError(
                                f"route_map_insert failed with status {status}"
                            )
                symbols = {}
                for sym in exported:
                    getter_ptr = engine.raw_lookup(f"__trident_addr_{sym}")
                    assert getter_ptr, f"getter not found for {sym}"
                    # raw_lookup returns MLIR's void(void **) packed wrapper.
                    result = ctypes.c_void_p()
                    packed_args = (ctypes.c_void_p * 1)(ctypes.addressof(result))
                    ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_void_p))(getter_ptr)(
                        packed_args
                    )
                    assert result.value, f"function pointer not found for {sym}"
                    symbols[sym] = result.value
            except BaseException:
                # Unpublished maps can already own Launcher FFI functions. Clear
                # them even when the failing traceback keeps this frame alive.
                for installer, clearer in function_installers.values():
                    try:
                        clearer()
                    except BaseException:
                        pass
                for version in function_versions:
                    version.routes.clear()
                    version.bodies.clear()
                function_versions.clear()
                function_installers.clear()
                functions.clear()
                # A retained exception traceback must not itself pin this
                # uncommitted Host or a newly compiled Launcher.
                version = record = installer = clearer = engine = None
                records = ()
                raise
        self._sub_module_compile_count += 1
        return _CompiledSubModule(
            sub_mod, engine, symbols, route_ptrs, function_installers, function_versions
        )

    def _compile_dispatcher(self, compiled_entries, needed_symbols) -> _DispatcherState:
        started = time.perf_counter()
        sym_ptrs = {
            sym: ptr for entry in compiled_entries for sym, ptr in entry.symbols.items()
        }
        with self.ctx, ir.Location.unknown(self.ctx):
            dispatcher_mod = ir.Module.create()
            with ir.InsertionPoint(dispatcher_mod.body):
                for sym in needed_symbols:
                    tvm_ffi.api.PackFuncOp(
                        sym,
                        ir.TypeAttr.get(
                            ir.FunctionType.get(
                                [tvm_ffi.abi.PackArgumentsType.get()],
                                [tvm_ffi.api.AnyType.get()],
                            )
                        ),
                        sym_visibility="private",
                    )
            self._build_dispatcher(dispatcher_mod)
            passmanager.PassManager.parse(
                "builtin.module(trident-lowering-pipeline)"
            ).run(dispatcher_mod.operation)
            ptr_ty = ir.Type.parse("!llvm.ptr")
            i32_ty = ir.IntegerType.get_signless(32)
            slot_cells = {}
            functions = {
                op.sym_name.value: op
                for op in dispatcher_mod.body.operations
                if isinstance(op, llvm.LLVMFuncOp)
            }
            for sym in needed_symbols:
                function = functions.get(f"__tvm_ffi_{sym}")
                if function is None or len(function.body.blocks):
                    continue
                slot_cells[sym] = ctypes.c_void_p(sym_ptrs[sym])
                with ir.InsertionPoint(dispatcher_mod.body):
                    llvm.GlobalOp(
                        ptr_ty,
                        f"__trident_slot_{sym}",
                        ir.Attribute.parse("#llvm.linkage<external>"),
                    )
                block = function.body.blocks.append(
                    *function.function_type.value.inputs
                )
                with ir.InsertionPoint(block):
                    address = llvm.AddressOfOp(ptr_ty, f"__trident_slot_{sym}")
                    fp = llvm.LoadOp(ptr_ty, address.result)
                    res = llvm.CallOp(
                        i32_ty,
                        [fp.result, *block.arguments],
                        [],
                        ir.DenseI32ArrayAttr.get([]),
                    )
                    llvm.return_(arg=res.result)
            disp_engine = ExecutionEngine(
                dispatcher_mod, opt_level=3, shared_libs=find_runtime_libraries()
            )
            for sym, cell in slot_cells.items():
                disp_engine.raw_register_runtime(
                    f"__trident_slot_{sym}", ctypes.c_void_p(ctypes.addressof(cell))
                )
            disp_engine.initialize()
            ptr = disp_engine.raw_lookup(f"__tvm_ffi_{self.fn.__name__}")
            assert ptr, "dispatcher symbol not found"
        active_engines = [entry.engine for entry in compiled_entries]
        retired_resources = []
        readers_lock = threading.Lock()
        active_readers = [0]
        fn = runtime.Function.__from_mlir_packed_safe_call__(
            ptr,
            keep_alive_object=(
                disp_engine,
                slot_cells,
                active_engines,
                retired_resources,
            ),
        )

        def invoke(*values: Any) -> Any:
            with readers_lock:
                active_readers[0] += 1
            try:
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
            finally:
                with readers_lock:
                    active_readers[0] -= 1
                    if active_readers[0] == 0 and retired_resources:
                        retired_resources.clear()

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
        self._dispatcher_compile_count += 1
        self._host_jit_count += 1
        self._last_host_jit_seconds = time.perf_counter() - started
        return _DispatcherState(
            disp_engine,
            needed_symbols,
            slot_cells,
            active_engines,
            executor,
            retired_resources,
            readers_lock,
            active_readers,
        )

    def _compile_incremental(self, **kwargs) -> Callable[..., Any]:
        # Serialize host version preparation/publication with route writers.
        with self._dispatch_update_lock:
            return self._compile_incremental_locked(**kwargs)

    def _compile_incremental_locked(
        self,
        *,
        modules=None,
        replacement=None,
        force_recompile_all=False,
        route_initial_data=None,
        route_copy_from=None,
    ) -> Callable[..., Any]:
        started = time.perf_counter()
        needed_symbols = tuple(self._dispatcher.symbols())
        selected = list(self._sub_modules if modules is None else modules)
        entries = list(self._compiled_sub_modules)
        if replacement is not None:
            host_id, trial_module = replacement
            if not 0 <= host_id < len(selected):
                raise IndexError(f"invalid replacement host_id: {host_id}")
            selected[host_id] = trial_module
            copy_seed, initial_seed = self._collect_route_seed_for_host(host_id)
            trial_entry = self._compile_sub_module(
                trial_module,
                needed_symbols,
                route_initial_data if route_initial_data is not None else initial_seed,
                route_copy_from if route_copy_from is not None else copy_seed,
            )
            state = self._dispatcher_state
            if (
                modules is None
                and not force_recompile_all
                and state is not None
                and state.needed_symbols == needed_symbols
                and host_id < len(entries)
                and host_id < len(state.active_engines)
                and set(trial_entry.symbols) == set(entries[host_id].symbols)
                and set(trial_entry.symbols) <= state.slot_cells.keys()
            ):
                # Finish all preparation, including diagnostics, before publication.
                elapsed = time.perf_counter() - started
                next_jit_count = self._host_jit_count + 1
                new_resources = trial_entry.engine
                old_resources = state.active_engines[host_id]
                old_entries = self._compiled_sub_modules
                old_slots = {
                    sym: state.slot_cells[sym].value for sym in trial_entry.symbols
                }
                entries[host_id] = trial_entry
                try:
                    # The native pointer may become visible as soon as a cell is written.
                    state.active_engines[host_id] = new_resources
                    for sym, pointer in trial_entry.symbols.items():
                        state.slot_cells[sym].value = pointer
                    self._compiled_sub_modules = entries
                    with state.readers_lock:
                        if state.active_readers[0] > 0:
                            state.retired_resources.append(old_resources)
                        elif state.retired_resources:
                            state.retired_resources.clear()
                except BaseException:
                    # Retain the failed version for any reader which saw its pointer.
                    state.active_engines[host_id] = old_resources
                    for sym, pointer in old_slots.items():
                        state.slot_cells[sym].value = pointer
                    self._compiled_sub_modules = old_entries
                    with state.readers_lock:
                        if state.active_readers[0] > 0:
                            state.retired_resources.append(new_resources)
                        elif state.retired_resources:
                            state.retired_resources.clear()
                    raise
                self._publish_function_versions([trial_entry])
                self._host_jit_count = next_jit_count
                self._last_host_jit_seconds = elapsed
                return state.executor
        else:
            trial_entry = None
        compiled_entries = []
        for index, sub_mod in enumerate(selected):
            if replacement is not None and index == replacement[0]:
                entry = trial_entry
            elif (
                not force_recompile_all
                and index < len(entries)
                and entries[index].module is sub_mod
                and set(entries[index].symbols)
                == set(self._exported_symbols(sub_mod, needed_symbols))
            ):
                entry = entries[index]
            else:
                copy_seed, initial_seed = self._collect_route_seed_for_host(index)
                entry = self._compile_sub_module(
                    sub_mod,
                    needed_symbols,
                    route_initial_data
                    if route_initial_data is not None
                    else initial_seed,
                    route_copy_from if route_copy_from is not None else copy_seed,
                )
            compiled_entries.append(entry)
        state = self._compile_dispatcher(compiled_entries, needed_symbols)
        if modules is None:
            self._compiled_sub_modules = compiled_entries
            self._dispatcher_state = state
            self._publish_function_versions(compiled_entries)
        return state.executor

    @staticmethod
    def _publish_function_versions(entries):
        for entry in entries:
            for version in entry.function_versions:
                version.site.active_function_version = version

    def _collect_route_seed_for_host(self, host_id):
        copy_from, initial_data = {}, {}
        for site in self._dispatch_sites:
            if site.host_id == host_id and site.route_spec is not None:
                name = site.route_spec.site
                if site.active_route_ptr:
                    copy_from[name] = site.active_route_ptr
                else:
                    initial_data[name] = dict(site.route_map)
        return copy_from, initial_data

    def _bind_active_route_ptrs(self, host_id: int | None = None) -> None:
        for site in self._dispatch_sites:
            if site.route_spec is not None and (
                host_id is None or site.host_id == host_id
            ):
                site.active_route_ptr = self._compiled_sub_modules[
                    site.host_id
                ].route_ptrs.get(site.route_spec.site)

    def stub_compile_with_replacement(
        self, host_id, trial_module, route_initial_data=None, route_copy_from=None
    ):
        return self._compile_incremental(
            replacement=(host_id, trial_module),
            route_initial_data=route_initial_data,
            route_copy_from=route_copy_from,
        )

    def stub_compile(self, modules=None) -> Callable[..., Any]:
        with self._dispatch_update_lock:
            # Keep the old engines alive while every live Map is copied.
            old_entries = self._compiled_sub_modules
            old_state, old_executor = self._dispatcher_state, self.executor
            old_counts = (self._host_jit_count, self._dispatcher_compile_count)
            old_elapsed = getattr(self, "_last_host_jit_seconds", None)
            bindings = [(site, site.active_route_ptr) for site in self._dispatch_sites]
            try:
                executor = self._compile_incremental(
                    modules=modules, force_recompile_all=True
                )
                if modules is None:
                    self._bind_active_route_ptrs()
                    self.executor = executor
                return executor
            except BaseException:
                self._compiled_sub_modules = old_entries
                self._dispatcher_state, self.executor = old_state, old_executor
                self._host_jit_count, self._dispatcher_compile_count = old_counts
                if old_elapsed is not None:
                    self._last_host_jit_seconds = old_elapsed
                for site, pointer in bindings:
                    site.active_route_ptr = pointer
                raise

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
