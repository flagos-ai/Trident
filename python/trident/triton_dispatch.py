# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Native launch cases and a controlled, cache-preserving Triton cold path."""

from __future__ import annotations

import hashlib
import math
import operator
import re
import sys
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import patch

import torch
import triton
import tvm_ffi as runtime

from trident.core import ir, passmanager, register_all_dialects, register_all_passes
from trident.core.execution_engine import ExecutionEngine
from trident.utils.runtime import find_runtime_libraries
from trident.core.dialects import arith, gpu, scf, tvm_ffi
from trident.utils.monad import pure
from trident.utils.values import constant, native

_SOURCE_TUNERS = weakref.WeakKeyDictionary()


@contextmanager
def capture_triton_tuners():
    """Disable shape pruning only while Dynamo constructs the launch HOP."""
    from torch._dynamo.variables.functions import DynamoTritonHOPifier
    from triton.runtime import autotuner

    original = DynamoTritonHOPifier.call_triton_kernel
    original_autotune = autotuner.autotune
    sources = []
    policies = []

    def autotune(*args, **kwargs):
        decorate = original_autotune(*args, **kwargs)

        def wrap(fn):
            wrapped = decorate(fn)
            if sources:
                _SOURCE_TUNERS[wrapped] = sources[-1]
                for name, value in policies[-1].items():
                    setattr(wrapped, name, value)
                source_configs = getattr(sources[-1], "configs", None)
                if source_configs is not None and len(wrapped.configs) != len(
                    source_configs
                ):
                    raise RuntimeError(
                        "Dynamo wrapper changed the unpruned config mapping"
                    )
            return wrapped

        return wrap

    def call(self, variable, *args, **kwargs):
        kernel = variable.kernel
        source = _SOURCE_TUNERS.get(kernel, kernel)
        sources.append(source)
        saved = {}
        if isinstance(kernel, autotuner.Autotuner):
            for name in ("early_config_prune", "perf_model"):
                saved[name] = getattr(kernel, name)
                setattr(kernel, name, None)
        policies.append(policies[-1] if policies else saved.copy())
        try:
            return original(self, variable, *args, **kwargs)
        finally:
            for name, value in saved.items():
                setattr(kernel, name, value)
            policies.pop()
            sources.pop()

    with (
        torch._inductor.config.patch(
            unsafe_ignore_unsupported_triton_autotune_args=True
        ),
        patch.object(DynamoTritonHOPifier, "call_triton_kernel", call),
        patch.object(autotuner, "autotune", autotune),
    ):
        yield


GridExpr = tuple
_GRID_OPS = {
    operator.add: "add",
    operator.sub: "sub",
    operator.mul: "mul",
    operator.floordiv: "floordiv",
    operator.truediv: "truediv",
    operator.mod: "mod",
    operator.neg: "neg",
    max: "max",
    min: "min",
    torch.sym_max: "max",
    torch.sym_min: "min",
    math.ceil: "ceil",
    triton.cdiv: "cdiv",
    torch.sym_int: "int",
}


def build_grid_expr(value, operands):
    """Build a tuple recipe, extending the explicit SSA operand list at leaves."""
    if isinstance(value, int):
        return ("const", value)
    if isinstance(value, torch.fx.Node):
        if value.op == "call_function" and value.target in _GRID_OPS:
            return (
                "op",
                _GRID_OPS[value.target],
                *(build_grid_expr(a, operands) for a in value.args),
            )
        if value not in operands:
            operands.append(value)
        return ("operand", operands.index(value))
    raise TypeError(f"unsupported symbolic grid leaf: {value!r}")


def eval_grid_expr(expr, runtime_operand_values):
    if expr[0] == "const":
        return expr[1]
    if expr[0] == "operand":
        return runtime_operand_values[expr[1]]
    args = [eval_grid_expr(a, runtime_operand_values) for a in expr[2:]]
    operations = {
        "add": operator.add,
        "sub": operator.sub,
        "mul": operator.mul,
        "floordiv": operator.floordiv,
        "truediv": operator.truediv,
        "mod": operator.mod,
        "neg": operator.neg,
        "max": max,
        "min": min,
        "ceil": math.ceil,
        "int": int,
        "cdiv": lambda a, b: -(-a // b),
    }
    return operations[expr[1]](*args)


def emit_grid_expr(expr, dispatch_operands, loc=None):
    if expr[0] == "const":
        return native(constant(expr[1]))
    if expr[0] == "operand":
        return native(dispatch_operands[expr[1]])
    name = expr[1]
    # ceil(a / b) must avoid floating-point rounding and signed truncation.
    if name == "ceil" and expr[2][:2] == ("op", "truediv"):
        return emit_grid_expr(("op", "cdiv", *expr[2][2:]), dispatch_operands, loc)
    if name == "int" and expr[2][:2] == ("op", "truediv"):
        args = [emit_grid_expr(a, dispatch_operands, loc) for a in expr[2][2:]]
        return arith.divsi(*args, loc=loc)
    args = [emit_grid_expr(a, dispatch_operands, loc) for a in expr[2:]]
    if name in ("int", "ceil"):
        return args[0]
    if name == "neg":
        return arith.subi(native(constant(0)), args[0], loc=loc)
    if name == "cdiv":
        quotient = arith.floordivsi(*args, loc=loc)
        remainder = arith.subi(args[0], arith.muli(quotient, args[1], loc=loc), loc=loc)
        nonzero = arith.cmpi(
            arith.CmpIPredicate.ne, remainder, native(constant(0)), loc=loc
        )
        increment = arith.extui(ir.IntegerType.get_signless(64), nonzero, loc=loc)
        return arith.addi(quotient, increment, loc=loc)
    if name == "mod":
        quotient = arith.floordivsi(*args, loc=loc)
        return arith.subi(args[0], arith.muli(quotient, args[1], loc=loc), loc=loc)
    functions = {
        "add": arith.addi,
        "sub": arith.subi,
        "mul": arith.muli,
        "floordiv": arith.floordivsi,
        "max": arith.maxsi,
        "min": arith.minsi,
    }
    if name not in functions:
        raise ValueError(f"grid operation cannot be emitted as i64: {name}")
    result = args[0]
    for rhs in args[1:]:
        result = functions[name](result, rhs, loc=loc)
    return result


def strategy_name(tuner, strat):
    table = getattr(tuner, "_strategy_table", {})
    if strat is None:
        return "default"
    for name in ("default", "log", "align32"):
        if name in table and strat is table[name]:
            return name
    module = sys.modules.get("flag_gems.utils.libentry")
    if module is not None:
        for name, attribute in (
            ("default", "default_strategy"),
            ("log", "log2_strategy"),
            ("align32", "align32_strategy"),
        ):
            if strat is getattr(module, attribute, None):
                return name
    return None


def policy_fingerprint(tuner):
    if tuner is None:
        return ()
    strategies = getattr(tuner, "strategy", None)
    if not isinstance(strategies, (tuple, list)):
        strategies = [strategies] * len(tuner.keys)
    return (
        tuple(tuner.keys),
        tuple(map(id, strategies)),
        tuple(str(c) for c in tuner.configs),
        id(getattr(tuner, "early_config_prune", None)),
        id(getattr(tuner, "perf_model", None)),
    )


def dtype_fields(value):
    dtype = runtime.convert(value.dtype)
    return (dtype.type_code, dtype.bits, dtype.lanes)


def build_tuner_guard(tuner, names, values):
    if tuner is None:
        return ()
    strategies = getattr(tuner, "strategy", None)
    if not isinstance(strategies, (list, tuple)):
        strategies = [strategies] * len(tuner.keys)
    kinds = [strategy_name(tuner, s) for s in strategies]
    exact = (
        any(k is None for k in kinds)
        or getattr(tuner, "early_config_prune", None)
        or getattr(tuner, "perf_model", None)
    )
    guards = []
    for key, kind in zip(tuner.keys, kinds, strict=True):
        idx = names.index(key)
        value = values[idx]
        if type(value) is int:
            if not -(1 << 63) <= value < (1 << 63):
                raise ValueError("tuning key is outside i64")
            lower = upper = value
            if not exact and kind in ("log", "align32") and value >= 1:
                bucket = (
                    (1 << (value - 1).bit_length())
                    if kind == "log" or value <= 32
                    else ((value + 31) // 32) * 32
                )
                lower = (
                    1
                    if bucket == 1
                    else bucket // 2 + 1
                    if kind == "log" or value <= 32
                    else bucket - 31
                )
                upper = bucket
                if upper >= 1 << 63:
                    lower = upper = value
            guards.append(("int_range", idx, lower, upper))
        else:
            guards.append(("const", idx, value))
    for idx, value in enumerate(values):
        if isinstance(value, torch.Tensor):
            guards.append(("dtype", idx, *dtype_fields(value)))
        elif value is None:
            guards.append(("const", idx, None))
    return tuple(guards)


def constant_attr(value):
    from .importer import _constant_value_attribute

    return _constant_value_attribute(value, "dispatch")


def build_jit_guard(jit_fn, specialization, values):
    """Return pure attribute recipes in exact Triton signature order."""
    specs = []
    for param, (kind, descriptor), value in zip(
        jit_fn.params, specialization, values, strict=True
    ):
        if kind == "constexpr":
            specs.append(("constant", descriptor))
            continue
        fields = []
        pointer = kind.startswith("*")
        abi = (
            "!llvm.ptr"
            if pointer
            else "f" + kind[2:]
            if kind.startswith("fp")
            else "i" + kind[1:]
        )
        fields.append(("kind", abi))
        if kind.startswith("u"):
            fields.append(("is_unsigned", True))
        if pointer:
            if isinstance(value, torch.Tensor):
                fields.extend(
                    zip(
                        ("dtype_code", "dtype_bits", "dtype_lanes"), dtype_fields(value)
                    )
                )
            if descriptor == "D":
                fields.append(("divisibility", 16))
            elif descriptor == "" and not param.do_not_specialize_on_alignment:
                fields.append(("not_divisible", 16))
        elif kind[0] in "iu" and kind not in ("i1", "u1"):
            if kind == "i64" and not param.annotation_type:
                fields.append(("exclude_i32", True))
            if descriptor == "D":
                fields.append(("divisibility", 16))
            elif isinstance(descriptor, int) and not isinstance(descriptor, bool):
                # Annotated constants still occupy an integer slot in the cubin ABI.
                specs.append(("variable_const", tuple(fields), descriptor))
                continue
            elif descriptor == "" and not param.do_not_specialize:
                fields.append(("exclude_one", True))
                if not param.do_not_specialize_on_alignment:
                    fields.append(("not_divisible", 16))
        if type(value) is int:
            for field, constraint in fields:
                if field == "exclude_one":
                    assert value != 1, "JIT guard excludes its observed value of one"
                elif field == "divisibility":
                    assert value % constraint == 0, (
                        "JIT divisibility guard rejects value"
                    )
                elif field == "not_divisible":
                    assert value % constraint != 0, "JIT alignment guard rejects value"
        specs.append(("variable", tuple(fields)))
    return tuple(specs)


def specialization_attr(spec):
    if spec[0] == "constant":
        return ir.Attribute.parse(
            f"#tvm_ffi_api.constant_specialization<value = {constant_attr(spec[1])}>"
        )
    fields = ", ".join(
        f"{key} = {str(value).lower() if isinstance(value, bool) else value}"
        for key, value in spec[1]
    )
    return ir.Attribute.parse(f"#tvm_ffi_api.variable_specialization<{fields}>")


def clause_attr(spec):
    return ir.ArrayAttr.get(_guard_attrs(*_residual_key(spec, set())))


def _guard_attrs(tuner_guards, jit_guards):
    guards = []
    for guard in tuner_guards:
        kind, idx, *data = guard
        if kind == "int_range":
            attr = ir.Attribute.parse(
                f"#tvm_ffi_api.int_range_guard<lower = {data[0]}, upper = {data[1]}>"
            )
        elif kind == "const":
            attr = specialization_attr(("constant", data[0]))
        else:
            attr = specialization_attr(
                (
                    "variable",
                    (
                        ("kind", "!llvm.ptr"),
                        *zip(("dtype_code", "dtype_bits", "dtype_lanes"), data),
                    ),
                )
            )
        guards.append(
            ir.Attribute.parse(
                f"#tvm_ffi_api.operand_guard<index = {idx}, guard = {attr}>"
            )
        )
    for idx, jit in jit_guards:
        attr = specialization_attr(jit)
        guards.append(
            ir.Attribute.parse(
                f"#tvm_ffi_api.operand_guard<index = {idx}, guard = {attr}>"
            )
        )
        if jit[0] == "variable_const":
            guards.append(
                ir.Attribute.parse(
                    f"#tvm_ffi_api.operand_guard<index = {idx}, guard = "
                    f"#tvm_ffi_api.int_range_guard<lower = {jit[2]}, upper = {jit[2]}>>"
                )
            )
    return guards


@dataclass(frozen=True)
class PendingDispatchCase:
    tuner_guard: tuple
    specializations: tuple
    cubin: bytes
    arch: int
    kernel_name: str
    signature: tuple
    constexprs: tuple
    grid: tuple
    block: tuple
    shared: int
    cluster: tuple = (1, 1, 1)
    config_indices: tuple = ()

    @property
    def binary_name(self):
        return f"_trident_cubin_sm{self.arch}_{hashlib.sha256(self.cubin).hexdigest()[:16]}"

    @property
    def equivalence_key(self):
        abi = tuple(
            s[1]
            if s[0] == "constant"
            else (s[0], dict(s[1])["kind"], s[2])
            if s[0] == "variable_const"
            else dict(s[1])["kind"]
            for s in self.specializations
        )
        return (
            self.arch,
            hashlib.sha256(self.cubin).hexdigest(),
            self.kernel_name,
            self.signature,
            self.constexprs,
            abi,
            self.grid,
            self.block,
            self.shared,
            self.cluster,
        )


@dataclass(frozen=True)
class ArgSchema:
    dispatch_indices: tuple[int, ...]
    names: tuple[str, ...]
    mlir_types: tuple[str, ...]
    config_only_indices: tuple[int, ...]

    @property
    def schema_version(self):
        return (self.dispatch_indices, self.mlir_types, self.config_only_indices)


@dataclass(frozen=True)
class BodyKey:
    device: int
    arch: int
    cubin_sha256: str
    cubin_len: int
    kernel_name: str
    schema_version: tuple
    signature: tuple
    constexprs: tuple
    config_constants: tuple
    abi_specializations: tuple
    grid: tuple
    block: tuple
    shared: int
    cluster: tuple


def canonical_body_key(site, spec):
    return BodyKey(
        site.device,
        spec.arch,
        hashlib.sha256(spec.cubin).hexdigest(),
        len(spec.cubin),
        spec.kernel_name,
        site.arg_schema.schema_version,
        spec.signature,
        spec.constexprs,
        tuple((i, spec.specializations[i]) for i in spec.config_indices),
        tuple(_abi_specialization(s) for s in spec.specializations),
        spec.grid,
        spec.block,
        spec.shared,
        spec.cluster,
    )


@dataclass
class LauncherRecord:
    body_key: BodyKey
    cubin: bytes
    schema: ArgSchema
    engine: Any
    fn: runtime.Function
    export_name: str


RouteKey = tuple[int, ...]


@dataclass
class FunctionRouteVersion:
    site: Any
    engine: Any
    installer: runtime.Function
    clearer: runtime.Function
    semantic_epoch: tuple
    routes: dict[RouteKey, LauncherRecord] = field(default_factory=dict)
    bodies: dict[BodyKey, LauncherRecord] = field(default_factory=dict)
    disabled: bool = False
    schema: ArgSchema = field(init=False)
    route_spec: FunctionRouteSpec = field(init=False)

    def __post_init__(self):
        self.schema = self.site.arg_schema
        self.route_spec = self.site.function_route_spec

    def invalidate(self):
        self.disabled = True
        self.clearer()
        self.routes.clear()
        self.bodies.clear()


@dataclass(frozen=True)
class RouteFieldSpec:
    operand_index: int
    min_value: int
    max_value: int
    strategy: str
    jit_mode: str


@dataclass(frozen=True)
class FunctionRouteSpec:
    site: str
    fields: tuple[RouteFieldSpec, ...]
    residual_key: tuple
    residual_guard_attrs: tuple[str, ...]
    schema_indices: tuple[int, ...]

    @property
    def sanitized_site(self):
        if re.fullmatch(r"[a-zA-Z0-9_]+", self.site):
            return self.site
        return "encoded." + self.site.encode().hex()

    @property
    def install_symbol(self):
        return f"install_{self.sanitized_site}"

    @property
    def clear_symbol(self):
        return f"clear_{self.sanitized_site}"


def compute_field_code(field: RouteFieldSpec, value: int | torch.Tensor) -> int | None:
    code = _compute_route_code(field, value)
    if code is None or code < 0:
        return None
    return code


def compute_route_key(route: FunctionRouteSpec, observed_values) -> RouteKey | None:
    scalar = type(observed_values) is int
    if scalar and len(route.fields) != 1:
        return None
    words = []
    for spec in route.fields:
        value = observed_values if scalar else observed_values[spec.operand_index]
        code = compute_field_code(spec, value)
        if code is None:
            return None
        words.append(code)
    return tuple(words)


def _compute_route_code(route, value: int | torch.Tensor) -> int | None:
    if route.strategy == "ptr_align16":
        if not isinstance(value, torch.Tensor):
            return None
        return int((value.data_ptr() & 15) == 0)
    if type(value) is not int or not route.min_value <= value <= route.max_value:
        return None
    if route.strategy == "jit_only":
        div16 = (value & 15) == 0
        if route.jit_mode == "align16":
            return int(div16)
        if route.jit_mode == "align16_one":
            return 0 if value == 1 else 2 if div16 else 1
        return None
    if route.strategy == "align32":
        row = (
            0
            if value == 0
            else 1 + (value - 1).bit_length()
            if value <= 32
            else 6 + ((value - 1) >> 5)
        )
    elif route.strategy == "log":
        if value < 1:
            return None
        row = 1 + (value - 1).bit_length()
    elif route.strategy == "exact":
        row = value - route.min_value
    else:
        return None
    if route.jit_mode == "align16":
        idx = (row << 1) | int((value & 15) == 0)
    elif route.jit_mode == "none":
        idx = row
    else:
        return None
    return idx


def _strip_ptr_alignment(specialization):
    if specialization[0] != "variable":
        return specialization
    return "variable", tuple(
        (k, v)
        for k, v in specialization[1]
        if k not in ("divisibility", "not_divisible")
    )


def _residual_key(
    spec: PendingDispatchCase, int_excluded: set[int], ptr_align_indices=frozenset()
) -> tuple:
    tuner = tuple(g for g in spec.tuner_guard if g[1] not in int_excluded)
    jit = tuple(
        (
            idx,
            _strip_ptr_alignment(specialization)
            if idx in ptr_align_indices
            else specialization,
        )
        for idx, specialization in enumerate(spec.specializations)
        if idx not in int_excluded and idx not in spec.config_indices
    )
    return tuner, jit


def _residual_guard_attrs(
    spec: PendingDispatchCase, int_excluded: set[int], ptr_align_indices=frozenset()
) -> tuple[str, ...]:
    residual = _residual_key(spec, int_excluded, ptr_align_indices)
    return tuple(map(str, _guard_attrs(*residual)))


def _operand_jit_compatible(
    spec: PendingDispatchCase,
    operand_index: int,
    jit_mode: str,
    observed_value=None,
    strategy=None,
) -> bool:
    specialization = spec.specializations[operand_index]
    if strategy == "ptr_align16" or isinstance(observed_value, torch.Tensor):
        if specialization[0] != "variable" or not isinstance(
            observed_value, torch.Tensor
        ):
            return False
        fields = dict(specialization[1])
        div = fields.get("divisibility", 1)
        nondiv = fields.get("not_divisible", 1)
        aligned = (observed_value.data_ptr() & 15) == 0
        return (
            fields.get("kind") == "!llvm.ptr"
            and div in (1, 16)
            and nondiv in (1, 16)
            and (div == 16 or nondiv == 16)
            and (nondiv != 16 if aligned else div != 16)
        )
    if observed_value == 1 and specialization == ("constant", 1):
        return True
    if specialization[0] == "variable_const":
        fields = dict(specialization[1])
        return (
            observed_value == 1
            and specialization[2] == 1
            and bool(re.fullmatch(r"i\d+", fields.get("kind", "")))
            and not fields.get("exclude_i32", False)
        )
    if specialization[0] != "variable":
        return False
    fields = dict(specialization[1])
    if not re.fullmatch(r"i\d+", fields.get("kind", "")) or fields.get(
        "exclude_i32", False
    ):
        return False
    allowed = (
        (1,)
        if jit_mode == "none"
        else (1, 16)
        if jit_mode in ("align16", "align16_one")
        else ()
    )
    return all(
        fields.get(name, 1) in allowed for name in ("divisibility", "not_divisible")
    )


def _specialization_int_bounds(specialization) -> tuple[int, int] | None:
    if specialization[0] == "constant" and type(specialization[1]) is int:
        # Unannotated equal-to-one specializations otherwise use i32.
        return -(1 << 31), (1 << 31) - 1
    if specialization[0] not in ("variable", "variable_const"):
        return None
    fields = dict(specialization[1])
    kind = fields.get("kind")
    if kind not in ("i8", "i16", "i32", "i64"):
        return None
    width = int(kind[1:])
    if fields.get("is_unsigned", False):
        return 0, (1 << min(width, 63)) - 1
    return -(1 << (width - 1)), (1 << (width - 1)) - 1


def route_key_for_capture(site, spec, observed_values) -> RouteKey | None:
    route = site.function_route_spec
    if route is None:
        return None
    fields = route.fields
    int_excluded = {f.operand_index for f in fields if f.strategy != "ptr_align16"}
    ptr_align_indices = {f.operand_index for f in fields if f.strategy == "ptr_align16"}
    key = _residual_key(spec, int_excluded, ptr_align_indices)
    if key != route.residual_key or any(
        not _operand_jit_compatible(
            spec,
            field.operand_index,
            field.jit_mode,
            observed_values[field.operand_index],
            field.strategy,
        )
        for field in fields
    ):
        return None
    return compute_route_key(route, observed_values)


@dataclass
class DispatchSite:
    owner: Any
    host_id: int
    source_tuner: Any
    jit_fn: Any
    names: tuple
    configs: tuple
    grids: tuple
    call_indices: tuple
    call_constants: dict
    fallback_name: str
    fingerprint: tuple
    cases: list = field(default_factory=list)
    fallback_call_count: int = 0
    grid_config_kwargs: tuple = field(init=False)
    device: int = -1
    function_route_spec: FunctionRouteSpec | None = None
    arg_schema: ArgSchema | None = None
    seed_spec: PendingDispatchCase | None = None
    seed_key: RouteKey | None = None
    active_function_version: FunctionRouteVersion | None = None
    launcher_compile_count: int = 0

    def semantic_epoch(self):
        return (
            policy_fingerprint(self.source_tuner),
            self.device,
            self.arg_schema.schema_version if self.arg_schema else None,
        )

    def same_semantic_epoch(self) -> bool:
        return eligible(self) and (
            self.device < 0
            or triton.runtime.driver.active.get_current_device() == self.device
        )

    def __post_init__(self):
        # Configs themselves belong to the original tuner. Freeze the grid map
        # independently so later mutation cannot silently reinterpret a recipe.
        self.grid_config_kwargs = tuple(tuple(c.kwargs.items()) for c in self.configs)


def eligible(site):
    tuner = site.source_tuner
    if tuner is None:
        return True
    mode = getattr(tuner, "_run_mode", None)
    if mode is not None and getattr(mode, "value", mode) != "normal":
        return False
    if any(c.pre_hook for c in tuner.configs):
        return False
    hook = getattr(tuner, "shared_config_pre_hook", None)
    if hook and getattr(hook, "calls", [True]):
        return False
    fn = tuner.fn
    while not isinstance(fn, triton.JITFunction):
        return False  # Dynamic heuristics are not provably invariant.
    return policy_fingerprint(tuner) == site.fingerprint


def _pure_constant(value):
    return (
        value is None
        or isinstance(value, (bool, int, float, str))
        or (isinstance(value, tuple) and all(_pure_constant(item) for item in value))
    )


def snapshot(site, values, config_idx, kernel=None):
    if not eligible(site):
        return None
    if site.source_tuner is not None and any(
        not _pure_constant(values[site.names.index(key)])
        for key in site.source_tuner.keys
    ):
        return None
    device = triton.runtime.driver.active.get_current_device()
    cache, key_cache, _, _, binder = site.jit_fn.device_caches[device]
    call_kwargs = {name: values[idx] for name, idx in site.call_indices}
    call_kwargs.update(site.call_constants)
    config = site.configs[config_idx] if site.configs else None
    config_kwargs = config.all_kwargs() if config else {}
    bound, specialization, options = binder(
        **{
            **call_kwargs,
            **config_kwargs,
            "debug": call_kwargs.get("debug", site.jit_fn.debug)
            or triton.knobs.runtime.debug,
            "instrumentation_mode": triton.knobs.compilation.instrumentation_mode,
        }
    )
    if kernel is None:
        key = triton.runtime.jit.compute_cache_key(key_cache, specialization, options)
        kernel = cache.get(key)
    if kernel is None:
        raise RuntimeError("the actual launch is absent from the original JIT cache")
    if any(
        kind == "constexpr" and not _pure_constant(descriptor)
        for kind, descriptor in specialization
    ):
        return None
    if any(
        kind == "constexpr" and kernel.src.constants.get((param.num,)) != descriptor
        for param, (kind, descriptor) in zip(
            site.jit_fn.params, specialization, strict=True
        )
    ):
        return None
    parameter_values = [bound[p.name] for p in site.jit_fn.params]
    if not eligible(site):
        return None
    return PendingDispatchCase(
        build_tuner_guard(site.source_tuner, site.names, values),
        build_jit_guard(site.jit_fn, specialization, parameter_values),
        bytes(kernel.asm["cubin"]),
        kernel.metadata.target.arch,
        kernel.metadata.name,
        tuple(kernel.src.signature.items()),
        tuple(
            (p.name, s[1])
            for p, s in zip(site.jit_fn.params, specialization, strict=True)
            if s[0] == "constexpr"
        ),
        site.grids[config_idx],
        (kernel.metadata.num_warps * kernel.metadata.warp_size, 1, 1),
        kernel.metadata.shared,
        tuple(getattr(kernel.metadata, "cluster_dims", (1, 1, 1))),
        tuple(p.num for p in site.jit_fn.params if p.name not in call_kwargs),
    )


def _safe_remove_global_func(name):
    try:
        runtime.remove_global_func(name)
    except BaseException:
        pass


def register_fallback(site, owner):
    ref = weakref.ref(site)

    def trampoline(*args):
        current = ref()
        if current is None:
            return False
        gm = current.owner()
        try:
            execute_fallback(current, *args)
            return True
        except BaseException as exc:
            if gm is not None:
                gm._pending_fallback_error = exc
                gm._pending_dispatch_update = None
            return False

    runtime.register_global_func(site.fallback_name, trampoline, override=True)
    weakref.finalize(owner, _safe_remove_global_func, site.fallback_name)


def execute_fallback(site, *ffi_args):
    site.fallback_call_count += 1

    def restore(value):
        if isinstance(value, runtime.Tensor):
            return torch.from_dlpack(value)
        if isinstance(value, runtime.Array):
            return tuple(map(restore, value))
        return value

    if site.function_route_spec is not None:
        k = len(site.function_route_spec.fields)
        if len(ffi_args) < k + 1:
            raise ValueError("Function route fallback requires learn and all key words")
        learn = ffi_args[-(k + 1)]
        caller_key = ffi_args[-k:]
        ffi_args = ffi_args[: -(k + 1)]
        if learn and not all(type(word) is int for word in caller_key):
            learn, caller_key = False, None
    else:
        learn, caller_key = True, None
    values = tuple(map(restore, ffi_args))
    call_kwargs = {name: values[idx] for name, idx in site.call_indices}
    call_kwargs.update(site.call_constants)
    last = [0]
    last_matches = []

    def grid_fn(meta):
        matches = [
            i
            for i, kwargs in enumerate(site.grid_config_kwargs)
            if all(meta.get(k) == v for k, v in kwargs)
        ]
        if site.configs and not matches:
            raise RuntimeError("actual launch meta does not match an unpruned config")
        if len(matches) > 1 and len({site.grids[i] for i in matches}) != 1:
            raise RuntimeError("ambiguous configs have different symbolic grids")
        last_matches[:] = matches
        last[0] = matches[0] if matches else 0
        return tuple(eval_grid_expr(e, values) for e in site.grids[last[0]])

    entry = site.source_tuner or site.jit_fn
    try:
        launch_kwargs = call_kwargs
        if site.source_tuner is None and site.configs:
            launch_kwargs = {**site.configs[0].all_kwargs(), **call_kwargs}
        ret = entry[grid_fn](**launch_kwargs)
        if len(last_matches) > 1:
            chosen = getattr(entry, "best_config", None)
            matches = (
                [
                    i
                    for i in last_matches
                    if site.configs[i].all_kwargs() == chosen.all_kwargs()
                ]
                if chosen is not None
                else []
            )
            if len(matches) != 1:
                raise RuntimeError(
                    "cannot identify this call's config including launch options"
                )
            last[0] = matches[0]
        spec = (
            snapshot(
                site,
                values,
                last[0],
                ret if isinstance(ret, triton.compiler.CompiledKernel) else None,
            )
            if learn
            else None
        )
        gm = site.owner()
        if gm is not None and spec is not None and learn:
            observed_key = route_key_for_capture(site, spec, values)
            if site.function_route_spec is not None:
                gm._pending_dispatch_update = (
                    site,
                    spec,
                    observed_key,
                    caller_key,
                    site.semantic_epoch(),
                )
            else:
                gm._pending_dispatch_update = (site, spec, observed_key)
    finally:
        for name, empty in (
            ("nargs", None),
            ("_last_benchmark_args", ()),
            ("_last_benchmark_meta", {}),
        ):
            if hasattr(entry, name):
                setattr(entry, name, empty)


def insert_binary(module, spec):
    module.operation.attributes["gpu.container_module"] = ir.UnitAttr.get()
    if any(
        isinstance(op, gpu.BinaryOp) and op.sym_name.value == spec.binary_name
        for op in module.body.operations
    ):
        return
    cubin = "".join(f"\\{byte:02X}" for byte in spec.cubin)
    obj = ir.Attribute.parse(
        f'#gpu.object<#nvvm.target<chip = "sm_{spec.arch}">, "{cubin}">'
    )
    with ir.InsertionPoint(module.body):
        gpu.binary(
            spec.binary_name,
            ir.ArrayAttr.get([obj]),
            offloading_handler=ir.Attribute.parse("#gpu.select_object"),
        )


def _abi_specialization(specialization):
    if specialization[0] in ("variable", "variable_const"):
        return (
            "variable",
            tuple(
                (k, v)
                for k, v in specialization[1]
                if k
                in ("kind", "is_unsigned", "dtype_code", "dtype_bits", "dtype_lanes")
            ),
        )
    return specialization


def emit_case(dispatch, index, operands, spec):
    block = dispatch.regions[index].blocks.append()
    with ir.InsertionPoint(block):
        grid = [emit_grid_expr(e, operands) for e in spec.grid]
        block_dims = [native(constant(v)) for v in spec.block]
        shared = arith.trunci(
            ir.IntegerType.get_signless(32), native(constant(spec.shared))
        )
        launched = tvm_ffi.api.kernel_launch(
            dispatch.result.type,
            ir.Attribute.parse(f"@{spec.binary_name}::@{spec.kernel_name}"),
            *grid,
            *block_dims,
            [
                constant(spec.specializations[i][1])
                if i in spec.config_indices
                else value
                for i, value in enumerate(operands[: len(spec.specializations)])
            ],
            ir.ArrayAttr.get([specialization_attr(s) for s in spec.specializations]),
            cluster_size_x=native(constant(spec.cluster[0])),
            cluster_size_y=native(constant(spec.cluster[1])),
            cluster_size_z=native(constant(spec.cluster[2])),
            dynamic_shared_memory_size=shared,
        )
        tvm_ffi.api.DispatchYieldOp(launched)


def emit_fallback(dispatch, operands, name):
    block = dispatch.regions[-1].blocks.append()
    with ir.InsertionPoint(block):
        success = tvm_ffi.api.GlobalCallOp(
            tvm_ffi.abi.BoolType.get(), name, operands
        ).result
        branch = scf.IfOp(native(success), [dispatch.result.type], has_else=True)
        with ir.InsertionPoint(branch.then_block):
            scf.yield_([pure(constant(None))])
        with ir.InsertionPoint(branch.else_block):
            scf.yield_(tvm_ffi.monad.FailOp([dispatch.result.type]).results)
        tvm_ffi.api.DispatchYieldOp(branch.results[0])


def clause_subsumes(existing, incoming):
    """Prove implication within one conjunction, preserving alternative pairing."""
    incoming_text = set(map(str, incoming))
    pattern = re.compile(
        r"#tvm_ffi_api.operand_guard<index = (\d+), guard = #tvm_ffi_api.int_range_guard<lower = (-?\d+), upper = (-?\d+)>>"
    )
    ranges = [
        tuple(map(int, match.groups()))
        for text in incoming_text
        if (match := pattern.fullmatch(text))
    ]
    for guard in map(str, existing):
        if guard in incoming_text:
            continue
        match = pattern.fullmatch(guard)
        if match is None:
            return False
        idx, lower, upper = map(int, match.groups())
        if not any(i == idx and lower <= lo <= hi <= upper for i, lo, hi in ranges):
            return False
    return True


def apply_dispatch_update_to_trial(trial, site, new_spec):
    found = []

    def collect(op):
        if op.name != "tvm_ffi_api.triton_dispatch":
            return ir.WalkResult.ADVANCE
        fallback = op.regions[-1].blocks[0]
        if any(
            call.operation.name == "tvm_ffi_api.global.call"
            and ir.StringAttr(call.attributes["name"]).value == site.fallback_name
            for call in fallback.operations
        ):
            found.append(op)
        return ir.WalkResult.ADVANCE

    trial.operation.walk(collect)
    if len(found) != 1:
        raise RuntimeError("cannot uniquely identify the Triton dispatch update site")
    [operation] = found
    dispatch = operation.opview
    cases = list(dispatch.cases)
    records = list(site.cases)
    clause = clause_attr(new_spec)
    for alternatives in cases:
        if any(clause_subsumes(old, clause) for old in alternatives):
            return None
    for idx, old in enumerate(records):
        if old.equivalence_key == new_spec.equivalence_key:
            cases[idx] = ir.ArrayAttr.get([*cases[idx], clause])
            dispatch.operation.attributes["cases"] = ir.ArrayAttr.get(cases)
            for op in dispatch.regions[idx].blocks[0].operations:
                if op.operation.name == "tvm_ffi_api.kernel_launch":
                    op.operation.attributes["specializations"] = ir.ArrayAttr.get(
                        [
                            specialization_attr(_abi_specialization(s))
                            for s in old.specializations
                        ]
                    )
            trial.operation.verify()
            return records
    insert_binary(trial, new_spec)
    operands = list(dispatch.dispatchOperands)
    with ir.InsertionPoint(dispatch):
        replacement = tvm_ffi.api.TritonDispatchOp(
            dispatch.result.type,
            operands,
            ir.ArrayAttr.get([*cases, ir.ArrayAttr.get([clause])]),
            len(cases) + 2,
        )
    for idx in range(len(cases)):
        dispatch.regions[idx].blocks[0].append_to(replacement.regions[idx])
    emit_case(replacement, len(cases), operands, new_spec)
    dispatch.regions[-1].blocks[0].append_to(replacement.regions[-1])
    dispatch.result.replace_all_uses_with(replacement.result)
    dispatch.operation.erase()
    trial.operation.verify()
    return [*records, new_spec]


def _fx_free_symbols(value) -> frozenset:
    if isinstance(value, torch.fx.Node):
        value = value.meta.get("val")
    if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        return frozenset(value.node.expr.free_symbols)
    return frozenset()


def build_function_route_spec(
    site,
    spec,
    dispatch_values,
    observed_values,
    arg_schema,
    site_name,
    fx_operands=None,
):
    tuner = site.source_tuner
    if tuner is None or not eligible(site):
        return None
    if any(
        getattr(tuner, name, None) is not None
        for name in ("early_config_prune", "perf_model")
    ):
        return None
    strategies = getattr(tuner, "strategy", None)
    if not isinstance(strategies, (tuple, list)):
        strategies = [strategies] * len(tuner.keys)
    kinds = [strategy_name(tuner, strategy) for strategy in strategies]
    if any(kind not in ("default", "log", "align32") for kind in kinds):
        return None

    def is_constant(idx):
        return getattr(getattr(dispatch_values[idx], "owner", None), "name", None) in (
            "tvm_ffi_abi.constant.int",
            "arith.constant",
        )

    candidates = []
    int_excluded = set()
    key_strategies: dict[int, str] = {}
    for key_name, kind in zip(tuner.keys, kinds, strict=True):
        idx = site.names.index(key_name)
        if idx in key_strategies:
            if key_strategies[idx] != kind:
                return None
            continue
        key_strategies[idx] = kind
        if is_constant(idx):
            continue
        value = observed_values[idx]
        if type(value) is not int:
            return None
        if kind == "default":
            if ("int_range", idx, value, value) not in spec.tuner_guard:
                return None
            kind = "exact"
        param = site.jit_fn.params[idx]
        jit_mode = (
            "none"
            if param.do_not_specialize or param.do_not_specialize_on_alignment
            else "align16"
        )
        if not _operand_jit_compatible(spec, idx, jit_mode, observed_values[idx]):
            return None
        candidates.append((idx, kind, jit_mode))
        int_excluded.add(idx)
    if not candidates:
        return None
    for idx in range(len(spec.specializations)):
        if (
            idx in int_excluded
            or idx in spec.config_indices
            or is_constant(idx)
            or type(observed_values[idx]) is not int
            or idx >= len(site.jit_fn.params)
            or site.jit_fn.params[idx].do_not_specialize
            or site.jit_fn.params[idx].do_not_specialize_on_alignment
        ):
            continue
        if not _operand_jit_compatible(spec, idx, "align16_one", observed_values[idx]):
            # Unsupported integer guards must remain residual guards.
            continue
        candidates.append((idx, "jit_only", "align16_one"))
        int_excluded.add(idx)

    fields = []
    for idx, kind, mode in candidates:
        minimum = (
            -(1 << 31) if kind in ("jit_only", "exact") else 1 if kind == "log" else 0
        )
        maximum = (1 << 31) - 1
        bounds = _specialization_int_bounds(spec.specializations[idx])
        if bounds is None:
            return None
        minimum, maximum = max(minimum, bounds[0]), min(maximum, bounds[1])
        if minimum > maximum:
            return None
        fields.append(RouteFieldSpec(idx, minimum, maximum, kind, mode))

    ptr_align_indices = set()
    for idx in range(len(spec.specializations)):
        if (
            idx in int_excluded
            or idx in spec.config_indices
            or idx >= len(site.jit_fn.params)
            or not isinstance(observed_values[idx], torch.Tensor)
            or site.jit_fn.params[idx].do_not_specialize
            or site.jit_fn.params[idx].do_not_specialize_on_alignment
            or str(getattr(dispatch_values[idx], "type", None))
            not in ("!tvm_ffi_api.tensor", "!tvm_ffi_abi.tensor", "!llvm.ptr")
            or not _operand_jit_compatible(
                spec, idx, "align16", observed_values[idx], "ptr_align16"
            )
        ):
            continue
        fields.append(RouteFieldSpec(idx, 0, 0, "ptr_align16", "align16"))
        ptr_align_indices.add(idx)

    residual_key = _residual_key(spec, int_excluded, ptr_align_indices)
    attrs = _residual_guard_attrs(spec, int_excluded, ptr_align_indices)
    if fx_operands is not None:
        route_syms = frozenset().union(
            *(
                _fx_free_symbols(fx_operands[idx])
                for idx in int_excluded
                if idx < len(fx_operands)
            )
        )
        guarded_indices = {idx for idx, _ in residual_key[1]}
        guarded_indices.update(guard[1] for guard in residual_key[0])
        if any(
            idx < len(fx_operands) and route_syms & _fx_free_symbols(fx_operands[idx])
            for idx in guarded_indices
        ):
            return None
    route = FunctionRouteSpec(
        site_name, tuple(fields), residual_key, attrs, arg_schema.dispatch_indices
    )
    key = compute_route_key(route, observed_values)
    return None if key is None else (route, key)


def function_route_attr(route):
    indices = ", ".join(map(str, route.schema_indices))
    guards = ", ".join(route.residual_guard_attrs)
    fields = ", ".join(
        f"#tvm_ffi_api.route_field<operand_index = {field.operand_index}, "
        f"min_value = {field.min_value}, max_value = {field.max_value}, "
        f'strategy = "{field.strategy}", jit_mode = "{field.jit_mode}">'
        for field in route.fields
    )
    return ir.Attribute.parse(
        f'#tvm_ffi_api.function_route<site = "{route.site}", fields = [{fields}], '
        f"residual_guards = [{guards}], schema_indices = [{indices}]>"
    )


def emit_function_route_fallback(dispatch, operands, name, num_words):
    block = dispatch.regions[0].blocks.append(
        ir.IntegerType.get_signless(1), *([ir.IntegerType.get_signless(64)] * num_words)
    )
    with ir.InsertionPoint(block):
        learn, *words = (tvm_ffi.abi.to(arg) for arg in block.arguments)
        success = tvm_ffi.api.GlobalCallOp(
            tvm_ffi.abi.BoolType.get(), name, [*operands, learn, *words]
        ).result
        branch = scf.IfOp(native(success), [dispatch.result.type], has_else=True)
        with ir.InsertionPoint(branch.then_block):
            scf.yield_([pure(constant(None))])
        with ir.InsertionPoint(branch.else_block):
            scf.yield_(tvm_ffi.monad.FailOp([dispatch.result.type]).results)
        tvm_ffi.api.DispatchYieldOp(branch.results[0])


def compile_launcher(site, spec):
    ctx = ir.Context()
    register_all_dialects(ctx)
    register_all_passes()
    body_key = canonical_body_key(site, spec)
    export_name = f"launcher_{hashlib.sha256(repr(body_key).encode()).hexdigest()}"
    with ctx, ir.Location.unknown(ctx):
        module = ir.Module.create()
        insert_binary(module, spec)
        any_type = tvm_ffi.api.AnyType.get()
        with ir.InsertionPoint(module.body):
            fn_op = tvm_ffi.api.FuncOp(
                export_name,
                ir.TypeAttr.get(
                    ir.FunctionType.get(
                        [ir.Type.parse(t) for t in site.arg_schema.mlir_types],
                        [any_type],
                    )
                ),
                sym_visibility=ir.StringAttr.get("public"),
            )
            block = fn_op.add_entry_block()
            with ir.InsertionPoint(block):
                operands = [None] * (
                    len(site.arg_schema.dispatch_indices)
                    + len(site.arg_schema.config_only_indices)
                )
                for pos, index in enumerate(site.arg_schema.dispatch_indices):
                    operands[index] = block.arguments[pos]
                for index in site.arg_schema.config_only_indices:
                    operands[index] = constant(spec.specializations[index][1])
                grid = [emit_grid_expr(e, operands) for e in spec.grid]
                dims = [native(constant(v)) for v in spec.block]
                shared = arith.trunci(
                    ir.IntegerType.get_signless(32), native(constant(spec.shared))
                )
                result = tvm_ffi.api.kernel_launch(
                    tvm_ffi.monad.ResultType.get(tvm_ffi.abi.NoneType.get()),
                    ir.Attribute.parse(f"@{spec.binary_name}::@{spec.kernel_name}"),
                    *grid,
                    *dims,
                    operands[: len(spec.specializations)],
                    ir.ArrayAttr.get(
                        [
                            specialization_attr(_abi_specialization(s))
                            for s in spec.specializations
                        ]
                    ),
                    cluster_size_x=native(constant(spec.cluster[0])),
                    cluster_size_y=native(constant(spec.cluster[1])),
                    cluster_size_z=native(constant(spec.cluster[2])),
                    dynamic_shared_memory_size=shared,
                )
                success, _ = tvm_ffi.monad.unpack(result)
                outcome = scf.IfOp(success, [any_type], has_else=True)
                with ir.InsertionPoint(outcome.then_block):
                    scf.yield_([tvm_ffi.api.upcast(any_type, constant(None))])
                with ir.InsertionPoint(outcome.else_block):
                    scf.yield_(
                        [
                            tvm_ffi.api.upcast(
                                any_type, tvm_ffi.api.exception("LauncherGuardMatch")
                            )
                        ]
                    )
                tvm_ffi.api.return_(tvm_ffi.abi.constant_bool(True), outcome.results[0])
        module.operation.verify()
        passmanager.PassManager.parse("builtin.module(trident-lowering-pipeline)").run(
            module.operation
        )
        engine = ExecutionEngine(
            module, opt_level=3, shared_libs=find_runtime_libraries()
        )
        engine.initialize()
        ptr = engine.raw_lookup(f"__tvm_ffi_{export_name}")
        if not ptr:
            raise RuntimeError(f"missing packed entry {export_name}")
        fn = runtime.Function.__from_mlir_packed_safe_call__(
            ptr, keep_alive_object=engine
        )
    site.launcher_compile_count += 1
    owner = site.owner()
    if owner is not None:
        owner._launcher_compile_count += 1
    return LauncherRecord(
        body_key, spec.cubin, site.arg_schema, engine, fn, export_name
    )
