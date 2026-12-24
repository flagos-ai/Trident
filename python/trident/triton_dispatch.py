# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Function routes and a controlled, cache-preserving Triton cold path."""

from __future__ import annotations

import hashlib
import inspect
import logging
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

from trident.core import ir
from trident.core.dialects import arith, scf, tvm_ffi
from trident.utils.monad import pure
from trident.utils.values import constant, native

_SOURCE_TUNERS = weakref.WeakKeyDictionary()
_REBUILT_TUNERS = weakref.WeakSet()


def check_pruned_configs(configs, source):
    original = getattr(source, "configs", None)
    if original is None or len(configs) == len(original):
        return False
    # Dynamo computes grids from config.kwargs. Reuse a single remaining
    # grid only when every original config supplies the same grid meta.
    if len(configs) != 1 or any(c.kwargs != configs[0].kwargs for c in original):
        raise RuntimeError("Cannot reconstruct grids for pruned Triton configs")
    return True


def _loaded_libtuner_base():
    return getattr(sys.modules.get("flag_gems.utils.libentry"), "LibTuner", None)


def _is_supported_libtuner(source):
    base = _loaded_libtuner_base()
    if base is None or not isinstance(source, base):
        return False
    strategies = getattr(source, "strategy", None)
    return (
        _plain_tuner(source)
        and getattr(source, "perf_model", None) is None
        and not getattr(source, "strict_early_config_prune", False)
        and isinstance(strategies, (list, tuple))
        and len(strategies) == len(source.keys)
        and all(strategy_name(source, s) is not None for s in strategies)
    )


def _is_supported_native_tuner(source):
    return (
        type(source) is triton.runtime.autotuner.Autotuner
        and isinstance(source.fn, triton.JITFunction)
        and getattr(source, "perf_model", None) is None
        and not any(c.pre_hook for c in source.configs)
    )


def _rebuild_tuner(source, fn, factory, options, lib):
    if not options["configs"] and source.configs:
        raise ValueError("early_config_prune returned no configs")
    # Dynamo owns the normalized configs and any *remaining* pruning step.
    options.update(
        key=list(source.keys),
        reset_to_zero=source.reset_to_zero,
        restore_value=source.restore_value,
        # Generated reset/restore hooks close over the original tuner's state.
        pre_hook=source.pre_hook if source.user_defined_pre_hook else None,
        post_hook=source.post_hook if source.user_defined_post_hook else None,
        do_bench=vars(source).get("do_bench", source._do_bench),
    )
    if lib:
        factory = type(source)
        params = inspect.signature(factory.__init__).parameters
        # Policy subclasses may delegate via *args, **kwargs.
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            params = {
                **inspect.signature(_loaded_libtuner_base().__init__).parameters,
                **params,
            }
        options.update(fn=fn, arg_names=fn.arg_names, strategy=list(source.strategy))
        for name in params:
            if name.startswith(("benchmark_", "flagtune_")):
                if hasattr(source, "_" + name):
                    options[name] = getattr(source, "_" + name)
                elif hasattr(source, name):
                    options[name] = getattr(source, name)
        # Passing a resolved benchmark as a custom callback changes the
        # persistent table namespace. Recreate the built-in protocol instead.
        protocol = getattr(source, "benchmark_protocol", None)
        if protocol is not None:
            options.update(
                do_bench=None,
                benchmark_mode=protocol.requested_mode,
                warmup=protocol.warmup_ms,
                rep=protocol.measurement_ms,
            )
    else:
        params = inspect.signature(factory).parameters
        options["cache_results"] = source.cache_results
    result = factory(**{k: v for k, v in options.items() if k in params})
    return result if lib else result(fn)


@dataclass
class _TunerCapture:
    source: Any
    kernel_source: Any
    lib: bool
    # None lets Dynamo prune. Otherwise restore the suppressed callbacks.
    policy: dict | None


def _can_dynamo_prune(source):
    if source.early_config_prune is None:
        return True
    # Triton skips pruning entirely for a single config.
    if len(source.configs) <= 1:
        return False
    # Pruning to one config would skip the reset-only pre-hook after tuning.
    return not (source.reset_to_zero or source.user_defined_pre_hook)


@contextmanager
def capture_triton_tuners():
    """Preserve tuning policy across Dynamo's recursive normalization."""
    from torch._dynamo.variables.functions import DynamoTritonHOPifier
    from triton.runtime import autotuner

    original = DynamoTritonHOPifier.call_triton_kernel
    original_autotune = autotuner.autotune
    signature = inspect.signature(original_autotune)
    stack = []
    rebuilding = False

    def autotune(*args, **kwargs):
        if rebuilding or not stack:
            return original_autotune(*args, **kwargs)
        frame = stack[-1]
        source = frame.source

        def wrap(fn):
            nonlocal rebuilding
            rebuilding = True
            try:
                if frame.policy is None:
                    options = signature.bind(*args, **kwargs).arguments
                    wrapped = _rebuild_tuner(
                        source, fn, original_autotune, options, frame.lib
                    )
                else:
                    wrapped = original_autotune(*args, **kwargs)(fn)
            finally:
                rebuilding = False
            if frame.policy is None:
                _REBUILT_TUNERS.add(wrapped)
            else:
                for name, value in frame.policy.items():
                    setattr(wrapped, name, value)
                check_pruned_configs(wrapped.configs, source)
            _SOURCE_TUNERS[wrapped] = source
            return wrapped

        return wrap

    def call(self, variable, *args, **kwargs):
        kernel = variable.kernel
        source = _SOURCE_TUNERS.get(kernel, kernel)
        saved = {}
        if stack and stack[-1].source is source:
            frame = stack[-1]
            # Dynamo drops the source when moving num_warps etc. into
            # configs. Its next pruning step needs it to build AttrSource.
            if (
                kernel in _REBUILT_TUNERS
                and getattr(variable, "kernel_source", None) is None
            ):
                variable.kernel_source = frame.kernel_source
        else:
            lib = _is_supported_libtuner(source)
            kernel_source = getattr(variable, "kernel_source", None)
            supported = (
                lib or _is_supported_native_tuner(source)
            ) and _can_dynamo_prune(source)
            frame = _TunerCapture(
                source, kernel_source, lib, None if supported else saved
            )
        stack.append(frame)
        try:
            if frame.policy is not None and isinstance(kernel, autotuner.Autotuner):
                for name in ("early_config_prune", "perf_model"):
                    saved[name] = getattr(kernel, name)
                    setattr(kernel, name, None)
            return original(self, variable, *args, **kwargs)
        finally:
            stack.pop()
            for name, value in saved.items():
                setattr(kernel, name, value)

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
        value = dispatch_operands[expr[1]]
        if isinstance(value.type, ir.IntegerType):
            if value.type.width == 64:
                return value
            return arith.extsi(ir.IntegerType.get_signless(64), value, loc=loc)
        return native(value)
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


def dtype_fields(value):
    dtype = runtime.convert(value.dtype)
    return (dtype.type_code, dtype.bits, dtype.lanes)


def build_tuner_guard(tuner, names, values, fixed_indices=frozenset()):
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
        if idx in fixed_indices:
            continue
        if isinstance(value, torch.Tensor):
            guards.append(("dtype", idx, *dtype_fields(value)))
        elif value is None:
            guards.append(("const", idx, None))
    return tuple(guards)


def constant_attr(value):
    from .importer import _constant_value_attribute

    return _constant_value_attribute(value, "dispatch")


def _needs_alignment(param):
    return not param.do_not_specialize and not param.do_not_specialize_on_alignment


def build_jit_guard(jit_fn, specialization, values):
    """Preserve the complete cold signature and static launch attributes.

    Dynamic selection combines JIT alignment and tuner dtype once in
    build_function_route_spec. These recipes also identify the kernel body.
    """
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
            elif descriptor == "" and _needs_alignment(param):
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


@dataclass(frozen=True)
class KernelLaunchSpec:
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
    num_ctas: int = 1
    requires_scratch: bool = False
    launch_cooperative_grid: bool = False
    launch_pdl: bool = False
    config_values: tuple = ()


@dataclass(frozen=True)
class ArgSchema:
    dispatch_indices: tuple[int, ...]
    names: tuple[str, ...]
    mlir_types: tuple[str, ...]
    config_only_indices: tuple[int, ...]

    @property
    def schema_version(self):
        return (self.dispatch_indices, self.mlir_types, self.config_only_indices)


def _effective_cluster(spec):
    if spec.cluster == (1, 1, 1) and getattr(spec, "num_ctas", 1) > 1:
        return (spec.num_ctas, 1, 1)
    return spec.cluster


def launch_kind(spec):
    return int(_effective_cluster(spec) != (1, 1, 1))


def supported_launch(spec):
    cluster = _effective_cluster(spec)
    return (
        not (spec.requires_scratch or spec.launch_cooperative_grid or spec.launch_pdl)
        and len(spec.block) == len(cluster) == 3
        and all(type(v) is int and 0 < v < 2**31 for v in (*spec.block, *cluster))
        and (spec.num_ctas == 1 or spec.num_ctas == math.prod(cluster))
        and 0 <= spec.shared < 2**31
    )


def _config_values(spec):
    values = dict(spec.config_values)
    for i in spec.config_indices:
        if not 0 <= i < len(spec.specializations):
            raise ValueError("invalid config-only index")
        s = spec.specializations[i]
        if s[0] in ("constant", "variable_const"):
            values[i] = s[-1]
    return values


def _candidate_bindings(site):
    grids = site.grids
    if not site.configs:
        for grid in grids:
            yield grid, _config_values(site.seed_spec)
        return
    if len(grids) == 1:
        grids = grids * len(site.configs)
    for grid, config in zip(grids, site.configs, strict=True):
        yield (
            grid,
            {
                i: config.kwargs[site.names[i]]
                for i in site.arg_schema.config_only_indices
                if site.names[i] in config.kwargs
            },
        )


class GridCatalog:
    """Site-local IDs for structural grid recipes in original dispatch slots."""

    def __init__(self, site):
        self.schema = site.arg_schema
        self.types = dict(
            zip(self.schema.dispatch_indices, self.schema.mlir_types, strict=True)
        )
        ids = {}
        for grid, values in _candidate_bindings(site):
            try:
                normalized = self._normalize(grid, values)
            except ValueError:
                continue
            ids.setdefault(normalized, len(ids))
        self.entries = tuple(ids)
        self._ids = ids
        if self.resolve(site.seed_spec.grid, site.seed_spec) is None:
            raise ValueError("seed grid cannot be bound to a Host recipe")

    def _normalize(self, grid, values):
        def visit(expr, division=False):
            match expr:
                case ("operand", i) if i in self.schema.config_only_indices:
                    return visit(("const", values.get(i)))
                case ("operand", i) if self.types.get(i) in (
                    "!tvm_ffi_abi.int",
                    "i64",
                    "i32",
                ):
                    return ("operand", i)
                case ("const", v) if type(v) is int and -(2**63) <= v < 2**63:
                    return ("const", v)
                case ("op", op, *args) if op in _GRID_OPS.values():
                    if op == "truediv" and not division:
                        raise ValueError("unconverted grid division")
                    arity = 1 if op in ("ceil", "int", "neg") else 2
                    if len(args) == arity or (op in ("min", "max") and len(args) > 2):
                        return (
                            "op",
                            op,
                            *(visit(arg, op in ("ceil", "int")) for arg in args),
                        )
            raise ValueError("unsupported grid expression")

        if len(grid) != 3:
            raise ValueError("expected a 3D grid")
        return tuple(map(visit, grid))

    def resolve(self, grid, spec):
        try:
            return self._ids.get(self._normalize(grid, _config_values(spec)))
        except ValueError:
            return None


@dataclass(frozen=True)
class LaunchLayout:
    # A source is either the original dispatch index or ("config", index, value).
    params: tuple
    guards: tuple

    @property
    def specs(self):
        return self.params + self.guards


def _native_kinds(source_type):
    if source_type in ("!tvm_ffi_api.tensor", "!tvm_ffi_abi.tensor", "!llvm.ptr"):
        return ("!llvm.ptr",)
    if source_type in ("!tvm_ffi_abi.bool", "i1"):
        return ("i1",)
    if source_type in ("!tvm_ffi_abi.int", "i32", "i64"):
        return ("i32", "i64", "i8", "i16")
    if source_type in ("!tvm_ffi_abi.float", "f64"):
        return ("f32", "f64")
    if source_type == "f32":
        return ("f32",)
    return ()


def make_launch_layout(site, spec):
    schema = site.arg_schema
    if spec.config_indices != schema.config_only_indices:
        raise ValueError("inconsistent config-only slots")
    types = dict(zip(schema.dispatch_indices, schema.mlir_types, strict=True))
    config = _config_values(spec)
    params, guards = [], []
    if set(types).intersection(spec.config_indices) or len(types) != len(
        schema.dispatch_indices
    ):
        raise ValueError("ambiguous dispatch schema")
    for i, raw in enumerate(spec.specializations):
        s = _abi_specialization(raw)
        source = i
        if i in spec.config_indices:
            if s[0] == "constant":
                continue
            value = config.get(i)
            if type(value) is int:
                bounds = _specialization_int_bounds(s)
                if not bounds or not bounds[0] <= value <= bounds[1]:
                    raise ValueError("config value is outside parameter range")
            source = ("config", i, value)
            source_type = {int: "i64", bool: "i1", float: "f64"}.get(type(value))
        elif i in types:
            if s[0] == "constant":
                guards.append((i, s))
                continue
            source_type = types[i]
        else:
            raise ValueError("kernel parameter missing from dispatch schema")
        if s[0] != "variable" or dict(s[1]).get("kind") not in _native_kinds(
            source_type
        ):
            raise ValueError("unsupported kernel parameter type")
        fields = dict(s[1])
        if fields.get("is_unsigned") and not fields["kind"].startswith("i"):
            raise ValueError("unsigned flag on non-integer parameter")
        dtype = tuple(
            fields.get(k) for k in ("dtype_code", "dtype_bits", "dtype_lanes")
        )
        if any(v is not None for v in dtype) and not (
            fields["kind"] == "!llvm.ptr"
            and all(type(v) is int for v in dtype)
            and 0 <= dtype[0] < 256
            and 0 < dtype[1] < 256
            and 0 < dtype[2] < 65536
        ):
            raise ValueError("invalid tensor dtype")
        params.append((source, s))
    return LaunchLayout(tuple(params), tuple(guards))


class LayoutCatalog:
    """One direct ABI plus a deterministic pool of native slots for indexed launches."""

    def __init__(self, site):
        seed = make_launch_layout(site, site.seed_spec)
        self.entries = (seed,)
        self.arity = len(site.seed_spec.specializations)
        self._dispatch = {i for i in site.arg_schema.dispatch_indices if i < self.arity}
        candidates = []
        for i, typ in zip(
            site.arg_schema.dispatch_indices, site.arg_schema.mlir_types, strict=True
        ):
            if i >= self.arity:
                continue
            for kind in _native_kinds(typ):
                candidates.append((i, ("variable", (("kind", kind),))))
        for source, s in seed.params:
            if isinstance(source, tuple):
                _, i, _ = source
                for _, bindings in _candidate_bindings(site):
                    if i in bindings and type(bindings[i]) is type(source[2]):
                        candidates.append((("config", i, bindings[i]), s))
        self.candidate_specs = tuple(dict.fromkeys(candidates))
        if len(self.candidate_specs) > 65536:
            raise ValueError("too many native slots")
        self._slots = {item: i for i, item in enumerate(self.candidate_specs)}

    def resolve(self, layout):
        if layout == self.entries[0]:
            return 0, ()
        sources = [i for i, _ in layout.specs if isinstance(i, int)]
        if len(sources) != len(self._dispatch) or set(sources) != self._dispatch:
            return None
        order = [i if isinstance(i, int) else i[1] for i, _ in layout.params]
        if order != sorted(set(order)):
            return None
        # Indexed hits rely on the route classifier and fixed bindings for
        # omitted constants. Only equal-to-one can vary across routed keys.
        for guard in layout.guards:
            if guard not in self.entries[0].guards and (
                guard[1] != ("constant", 1) or type(guard[1][1]) is not int
            ):
                return None
        slots = []
        for source, s in layout.params:
            if isinstance(source, int):
                # Unsigned and signed integer storage has the same native iN
                # type. Range checks belong to the route domain.
                # All pointer dtypes share one physical pointer slot. Keep
                # the complete specialization in the record's layout.
                s = ("variable", (("kind", dict(s[1])["kind"]),))
            idx = self._slots.get((source, s))
            if idx is None:
                return None
            slots.append(idx)
        return -1, tuple(slots)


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
        tuple(sorted(_config_values(spec).items())),
        tuple(_abi_specialization(s) for s in spec.specializations),
        spec.grid,
        spec.block,
        spec.shared,
        _effective_cluster(spec),
    )


@dataclass
class KernelRecord:
    body_key: BodyKey
    cubin: bytes
    payload: Any
    layout: LaunchLayout
    grid: tuple
    kernel_entry: Any


RouteKey = tuple[int, ...]


@dataclass
class FunctionRouteVersion:
    site: Any
    engine: Any
    installer: runtime.Function
    clearer: runtime.Function
    routes: dict[RouteKey, KernelRecord] = field(default_factory=dict)
    bodies: dict[BodyKey, KernelRecord] = field(default_factory=dict)
    resources: dict[tuple, Any] = field(default_factory=dict)
    resource_cubins: dict[tuple, bytes] = field(default_factory=dict)
    device: int = field(init=False)
    disabled: bool = False
    schema: ArgSchema = field(init=False)

    def __post_init__(self):
        self.device = self.site.device
        self.schema = self.site.arg_schema

    def invalidate(self):
        self.disabled = True
        try:
            self.clearer()
        finally:
            self.routes.clear()
            self.bodies.clear()
            self.resources.clear()
            self.resource_cubins.clear()


_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1


@dataclass(frozen=True)
class IntegerClassification:
    operand_index: int
    bucket: str = "none"
    min_value: int = _I64_MIN
    max_value: int = _I64_MAX
    lower_proven: bool = False
    upper_proven: bool = False
    specialize_one: bool = False
    divisibility: int = 1
    abi_class: bool = False


@dataclass(frozen=True)
class TensorClassification:
    operand_index: int
    include_dtype: bool = False
    divisibility: int = 1


@dataclass(frozen=True)
class SingletonClassification:
    operand_index: int


Classification = IntegerClassification | TensorClassification | SingletonClassification


@dataclass(frozen=True)
class FunctionRouteSpec:
    site: str
    fields: tuple[Classification, ...]
    fixed_contract: tuple = ()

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


def compute_field_code(field: Classification, value: int | torch.Tensor) -> int | None:
    code = _compute_route_code(field, value)
    if code is None or not 0 <= code <= _I64_MAX:
        return None
    return code


def compute_route_key(route: FunctionRouteSpec, observed_values) -> RouteKey | None:
    scalar = type(observed_values) is int
    if scalar and len(route.fields) != 1:
        return None
    words = []
    for spec in route.fields:
        value = (
            None
            if isinstance(spec, SingletonClassification)
            else observed_values
            if scalar
            else observed_values[spec.operand_index]
        )
        code = compute_field_code(spec, value)
        if code is None:
            return None
        words.append(code)
    return tuple(words)


def _compute_route_code(route, value: int | torch.Tensor) -> int | None:
    if isinstance(route, SingletonClassification):
        return 0
    if route.divisibility not in (1, 16):
        return None
    align = route.divisibility == 16
    if isinstance(route, TensorClassification):
        if not isinstance(value, torch.Tensor):
            return None
        if not route.include_dtype:
            return int((value.data_ptr() & 15) == 0) if align else None
        code, bits, lanes = dtype_fields(value)
        if not (0 <= code < 256 and 0 < bits < 256 and 0 < lanes < 65536):
            return None
        word = code | (bits << 8) | (lanes << 16)
        return (word << 1) | int((value.data_ptr() & 15) == 0) if align else word
    if type(value) is not int or not route.min_value <= value <= route.max_value:
        return None
    if route.bucket == "none":
        base = 3 if route.abi_class and not _I32_MIN <= value <= _I32_MAX else 0
        if not align:
            return base + int(route.specialize_one and value == 1)
        divisible = int((value & 15) == 0)
        if route.specialize_one:
            return base + (0 if value == 1 else 1 + divisible)
        return base + divisible
    if route.bucket == "align32":
        row = (
            0
            if value == 0
            else 1 + (value - 1).bit_length()
            if value <= 32
            else 6 + ((value - 1) >> 5)
        )
    elif route.bucket == "log":
        if value < 1:
            return None
        row = 1 + (value - 1).bit_length()
    elif route.bucket == "exact":
        row = value - route.min_value
    else:
        return None
    return (row << 1) | int((value & 15) == 0) if align else row


def _operand_jit_compatible(spec, operand_index, observed_value):
    s = spec.specializations[operand_index]
    if s[0] == "constant":
        return type(s[1]) is type(observed_value) and s[1] == observed_value
    if s[0] == "variable_const" and (
        type(s[2]) is not type(observed_value) or s[2] != observed_value
    ):
        return False
    if s[0] not in ("variable", "variable_const"):
        return False
    fields = dict(s[1])
    kind = fields.get("kind")
    if isinstance(observed_value, torch.Tensor):
        if kind != "!llvm.ptr":
            return False
        for key, val in zip(
            ("dtype_code", "dtype_bits", "dtype_lanes"), dtype_fields(observed_value)
        ):
            if fields.get(key, val) != val:
                return False
        value = observed_value.data_ptr()
    elif type(observed_value) is int:
        bounds = _specialization_int_bounds(s)
        value = observed_value
        if not bounds or not bounds[0] <= value <= bounds[1]:
            return False
        if fields.get("exclude_i32") and _I32_MIN <= value <= _I32_MAX:
            return False
        if fields.get("exclude_one") and value == 1:
            return False
    else:
        return (type(observed_value) is bool and kind == "i1") or (
            type(observed_value) is float and kind in ("f32", "f64")
        )
    return (
        fields.get("divisibility", 1) in (1, 16)
        and fields.get("not_divisible", 1) in (1, 16)
        and (fields.get("divisibility") != 16 or value % 16 == 0)
        and (fields.get("not_divisible") != 16 or value % 16 != 0)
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


def _bound_signature_matches(site, spec, values):
    # Reconstruct the original call, including JIT defaults. The real binder
    # distinguishes constexpr 1 from an annotated 1 occupying an ABI slot.
    if not site.is_eligible_on_current_device() or not supported_launch(spec):
        return False
    if (
        spec.config_indices != site.arg_schema.config_only_indices
        or spec.arch != site.seed_spec.arch
    ):
        return False
    if tuple(i for i, _ in spec.config_values) != spec.config_indices:
        return False
    binder = site.jit_fn.device_caches[site.device][-1]
    kwargs = {name: values[i] for name, i in site.call_indices}
    kwargs.update(site.call_constants)
    params = site.jit_fn.params
    for grid, config in zip(site.grids, site.configs, strict=True):
        if grid != spec.grid:
            continue
        bound, signature, _ = binder(**{**kwargs, **config.all_kwargs()})
        if any(
            type(bound[params[i].name]) is not type(value)
            or bound[params[i].name] != value
            for i, value in spec.config_values
        ):
            continue
        return (
            spec.signature
            == tuple((p.name, s[0]) for p, s in zip(params, signature, strict=True))
            and spec.constexprs
            == tuple(
                (p.name, s[1])
                for p, s in zip(params, signature, strict=True)
                if s[0] == "constexpr"
            )
            and spec.specializations
            == build_jit_guard(site.jit_fn, signature, [bound[p.name] for p in params])
        )
    return False


def route_key_for_capture(site, spec, observed_values) -> RouteKey | None:
    return _validated_route_key(site.function_route_spec, site, spec, observed_values)


def _validated_route_key(route, site, spec, observed_values):
    if route is None or len(spec.specializations) != len(site.jit_fn.params):
        return None
    if spec.tuner_guard != build_tuner_guard(
        site.source_tuner, site.names, observed_values, site.fixed_indices
    ):
        return None
    if getattr(site, "arg_schema", None) is not None and not _bound_signature_matches(
        site, spec, observed_values
    ):
        return None
    for pred, i, *args in route.fixed_contract:
        value = observed_values[i]
        s = spec.specializations[i]
        if pred == "constant" and (
            type(value) is not type(args[0]) or value != args[0] or s != args[1]
        ):
            return None
        if pred == "abi" and _abi_specialization(s) != args[0]:
            return None
        if pred == "dtype" and (
            not isinstance(value, torch.Tensor) or dtype_fields(value) != tuple(args)
        ):
            return None
        if pred == "width" and _specialization_int_bounds(s) != args[0]:
            return None
    if any(
        not _operand_jit_compatible(spec, i, observed_values[i])
        for i in range(len(spec.specializations))
        if i not in spec.config_indices
    ):
        return None
    return compute_route_key(route, observed_values)


@dataclass
class DispatchSite:
    """One imported launch. Tuning policy, configs and catalogs are fixed
    by its Host IR. A different policy requires a fresh capture.
    """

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
    # Original slots with a fixed scalar value or a fixed tensor dtype.
    fixed_indices: frozenset[int] = frozenset()
    fallback_call_count: int = 0
    grid_config_kwargs: tuple = field(init=False)
    device: int = -1
    function_route_spec: FunctionRouteSpec | None = None
    arg_schema: ArgSchema | None = None
    seed_spec: KernelLaunchSpec | None = None
    seed_key: RouteKey | None = None
    active_function_version: FunctionRouteVersion | None = None
    kernel_load_count: int = 0
    grid_catalog: GridCatalog | None = None
    layout_catalog: LayoutCatalog | None = None

    def is_eligible_on_current_device(self) -> bool:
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
    return _plain_tuner(tuner)


def _plain_tuner(tuner):
    mode = getattr(tuner, "_run_mode", None)
    if mode is not None and getattr(mode, "value", mode) != "normal":
        return False
    if any(c.pre_hook for c in tuner.configs):
        return False
    hook = getattr(tuner, "shared_config_pre_hook", None)
    if hook and getattr(hook, "calls", [True]):
        return False
    return isinstance(tuner.fn, triton.JITFunction)


def _pure_constant(value):
    return (
        value is None
        or isinstance(value, (bool, int, float, str))
        or (isinstance(value, tuple) and all(_pure_constant(item) for item in value))
    )


def _runtime_kwargs(jit_fn, call_kwargs):
    return {
        "debug": call_kwargs.get("debug", jit_fn.debug) or triton.knobs.runtime.debug,
        "instrumentation_mode": triton.knobs.compilation.instrumentation_mode,
    }


def bind_kernel_arguments(jit_fn, device, call_kwargs, config_kwargs=()):
    binder = jit_fn.device_caches[device][4]
    kwargs = dict(call_kwargs)
    kwargs.update(config_kwargs)
    kwargs.update(_runtime_kwargs(jit_fn, call_kwargs))
    return binder(**kwargs)


def lookup_compiled_kernel(
    jit_fn,
    device,
    specialization,
    options,
    kernel=None,
    *,
    missing_message="the actual launch is absent from the original JIT cache",
):
    if kernel is None:
        cache, key_cache, *_ = jit_fn.device_caches[device]
        key = triton.runtime.jit.compute_cache_key(key_cache, specialization, options)
        kernel = cache.get(key)
    if kernel is None:
        raise RuntimeError(missing_message)
    return kernel


def resolve_kernel_spec(site, values, config_idx, kernel=None, binding=None):
    if not eligible(site):
        return None
    if site.source_tuner is not None and any(
        not _pure_constant(values[site.names.index(key)])
        for key in site.source_tuner.keys
    ):
        return None
    device = triton.runtime.driver.active.get_current_device()
    call_kwargs = {name: values[idx] for name, idx in site.call_indices}
    call_kwargs.update(site.call_constants)
    if binding is None:
        config = site.configs[config_idx] if site.configs else None
        binding = bind_kernel_arguments(
            site.jit_fn, device, call_kwargs, config.all_kwargs() if config else ()
        )
    bound, specialization, options = binding
    kernel = lookup_compiled_kernel(
        site.jit_fn, device, specialization, options, kernel
    )
    if tuple(kernel.src.signature.items()) != tuple(
        (p.name, s[0]) for p, s in zip(site.jit_fn.params, specialization, strict=True)
    ):
        return None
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
    return KernelLaunchSpec(
        tuner_guard=build_tuner_guard(
            site.source_tuner, site.names, values, site.fixed_indices
        ),
        specializations=build_jit_guard(site.jit_fn, specialization, parameter_values),
        cubin=bytes(kernel.asm["cubin"]),
        arch=kernel.metadata.target.arch,
        kernel_name=kernel.metadata.name,
        signature=tuple(kernel.src.signature.items()),
        constexprs=tuple(
            (p.name, s[1])
            for p, s in zip(site.jit_fn.params, specialization, strict=True)
            if s[0] == "constexpr"
        ),
        grid=site.grids[config_idx],
        block=(kernel.metadata.num_warps * kernel.metadata.warp_size, 1, 1),
        shared=kernel.metadata.shared,
        cluster=tuple(getattr(kernel.metadata, "cluster_dims", (1, 1, 1))),
        config_indices=tuple(
            p.num for p in site.jit_fn.params if p.name not in call_kwargs
        ),
        num_ctas=getattr(kernel.metadata, "num_ctas", 1),
        requires_scratch=bool(
            getattr(kernel.metadata, "global_scratch_size", 0)
            or getattr(kernel.metadata, "profile_scratch_size", 0)
        ),
        launch_cooperative_grid=getattr(
            kernel.metadata, "launch_cooperative_grid", False
        ),
        launch_pdl=getattr(kernel.metadata, "launch_pdl", False),
        config_values=tuple(
            (p.num, bound[p.name])
            for p in site.jit_fn.params
            if p.name not in call_kwargs
        ),
    )


def _safe_remove_global_func(name):
    try:
        runtime.remove_global_func(name)
    except BaseException:
        pass


@dataclass(frozen=True)
class RouteUpdate:
    version: FunctionRouteVersion
    spec: KernelLaunchSpec
    observed_key: RouteKey | None
    caller_key: RouteKey


def register_fallback(site, owner):
    ref = weakref.ref(site)

    def trampoline(*args):
        current = ref()
        if current is None:
            return False
        gm = current.owner()
        try:
            update = execute_fallback(current, *args)
            if update is not None and gm is not None:
                gm._pending_dispatch_update = update
            return True
        except BaseException as exc:
            if gm is not None:
                gm._pending_fallback_error = exc
                gm._pending_dispatch_update = None
            return False

    runtime.register_global_func(site.fallback_name, trampoline, override=True)
    weakref.finalize(owner, _safe_remove_global_func, site.fallback_name)


def execute_fallback(site, *ffi_args) -> RouteUpdate | None:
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
        learn, caller_key = False, None
    version = site.active_function_version if learn else None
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
        launch_values = list(values)
        for name, value in site.grid_config_kwargs[last[0]] if matches else ():
            if name in site.names:
                launch_values[site.names.index(name)] = value
        return tuple(eval_grid_expr(e, launch_values) for e in site.grids[last[0]])

    entry = site.source_tuner or site.jit_fn
    try:
        launch_kwargs = call_kwargs
        if site.source_tuner is None and site.configs:
            launch_kwargs = {**site.configs[0].all_kwargs(), **call_kwargs}
        launch_args = []
        for name in entry.arg_names:
            if name not in launch_kwargs:
                break
            launch_args.append(launch_kwargs.pop(name))
        ret = entry[grid_fn](*launch_args, **launch_kwargs)
        if learn and len(last_matches) > 1:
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
        if version is None:
            return None
        spec = resolve_kernel_spec(
            site,
            values,
            last[0],
            ret if isinstance(ret, triton.compiler.CompiledKernel) else None,
        )
        # Unsupported launches say nothing about the validity of installed keys.
        if spec is not None and supported_launch(spec):
            return RouteUpdate(
                version,
                spec,
                route_key_for_capture(site, spec, values),
                caller_key,
            )
        return None
    finally:
        for name, empty in (
            ("nargs", None),
            ("_last_benchmark_args", ()),
            ("_last_benchmark_meta", {}),
        ):
            if hasattr(entry, name):
                setattr(entry, name, empty)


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


def emit_fallback(operands, name):
    result_type = tvm_ffi.monad.ResultType.get(tvm_ffi.abi.NoneType.get())
    success = tvm_ffi.api.GlobalCallOp(
        tvm_ffi.abi.BoolType.get(), name, operands
    ).result
    branch = scf.IfOp(native(success), [result_type], has_else=True)
    with ir.InsertionPoint(branch.then_block):
        scf.yield_([pure(constant(None))])
    with ir.InsertionPoint(branch.else_block):
        scf.yield_(tvm_ffi.monad.FailOp([result_type]).results)
    return branch.results[0]


def _integer_field(i, param, typ, specialization, strategy, fixed):
    bounds = _specialization_int_bounds(specialization)
    annotated = getattr(param, "annotation_type", "unknown")
    # A real, unannotated JIT parameter binds according to the signed i32
    # interval. A known annotation fixes both storage and signedness.
    variable_width = not annotated and typ in ("i64", "!tvm_ffi_abi.int")
    if strategy:
        lo = {"log": 1, "align32": 0, "exact": _I32_MIN}[strategy]
        bounds = max(lo, bounds[0]), min(_I32_MAX, bounds[1])
        variable_width = False
    elif variable_width:
        bounds = _I64_MIN, _I64_MAX
    if not variable_width:
        fixed.append(("width", i, _specialization_int_bounds(specialization)))
    one = strategy is None and not param.do_not_specialize
    align = _needs_alignment(param)
    if (
        not strategy
        and not one
        and not align
        and not variable_width
        and bounds == (_I64_MIN, _I64_MAX)
    ):
        return None
    return IntegerClassification(
        i,
        strategy or "none",
        *bounds,
        specialize_one=one,
        divisibility=16 if align else 1,
        abi_class=variable_width,
    )


def build_function_route_spec(
    site,
    spec,
    dispatch_values,
    observed_values,
    site_name,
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

    def reject(i, predicate, reason):
        logging.getLogger(__name__).debug(
            "Cannot route %s operand %s (%s): %s", site_name, i, predicate, reason
        )
        return None

    strategies = {}
    for key, kind in zip(tuner.keys, kinds, strict=True):
        i = site.names.index(key)
        if (
            i >= len(spec.specializations)
            or i in spec.config_indices
            or strategies.setdefault(i, kind) != kind
        ):
            return reject(i, "tuner key", "config-only or conflicting strategies")
    if spec.tuner_guard != build_tuner_guard(
        tuner, site.names, observed_values, site.fixed_indices
    ):
        return reject("?", "tuner", "seed guard does not match observed values")
    tuners, integers, tensors, fixed = [], [], [], []
    # Cover every predicate at its original operand index. There are no
    # remaining dependencies requiring symbolic independence or sample hints.
    for i, s in enumerate(spec.specializations):
        if i in spec.config_indices:
            continue
        value = observed_values[i]
        param = site.jit_fn.params[i]
        typ = str(getattr(dispatch_values[i], "type", None))
        if not _operand_jit_compatible(spec, i, value):
            return reject(
                i, "JIT specialization", "incompatible seed or unsupported operand"
            )
        if (
            s[0] == "variable"
            and not _needs_alignment(param)
            and any(k in ("divisibility", "not_divisible") for k, _ in s[1])
        ):
            return reject(i, "alignment", "descriptor conflicts with JIT options")
        if i in site.fixed_indices and not isinstance(value, torch.Tensor):
            if type(value) is float and math.isnan(value):
                return reject(i, "constant", "NaN cannot prove equality")
            fixed.append(("constant", i, value, s))
            continue
        if isinstance(value, torch.Tensor):
            if i in strategies:
                return reject(i, "tuner", "tensor object identity is not classifiable")
            align = _needs_alignment(param)
            if i in site.fixed_indices:
                fixed.append(("dtype", i, *dtype_fields(value)))
                if not align:
                    continue
            elif typ not in ("!tvm_ffi_api.tensor", "!tvm_ffi_abi.tensor"):
                return reject(i, "dtype", "source has no tensor descriptor")
            tensors.append(
                TensorClassification(
                    i,
                    include_dtype=i not in site.fixed_indices,
                    divisibility=16 if align else 1,
                )
            )
        elif type(value) is int:
            if getattr(param, "is_constexpr", False) or (
                s[0] in ("constant", "variable_const") and value != 1
            ):
                return reject(i, "constexpr", "no constant proof")
            if typ not in ("!tvm_ffi_abi.int", "i64", "i32"):
                return reject(i, "integer", "unavailable original integer value")
            strategy = strategies.get(i)
            if strategy == "default":
                strategy = "exact"
            field = _integer_field(i, param, typ, s, strategy, fixed)
            if field:
                (integers if field.bucket == "none" else tuners).append(field)
        elif (
            i not in strategies and s[0] == "variable" and type(value) in (float, bool)
        ):
            fixed.append(("abi", i, _abi_specialization(s)))
        else:
            return reject(i, "constant", "no proof or runtime classification")
    tuners.sort(key=lambda f: list(strategies).index(f.operand_index))
    fields = (*tuners, *integers, *tensors)
    if not fields:
        if not dispatch_values:
            return reject("?", "singleton", "no placeholder operand")
        fields = (SingletonClassification(0),)
    route = FunctionRouteSpec(site_name, fields, tuple(fixed))
    key = _validated_route_key(route, site, spec, observed_values)
    if key is None:
        for field in fields:
            if compute_field_code(field, observed_values[field.operand_index]) is None:
                return reject(
                    field.operand_index,
                    type(field).__name__,
                    "seed outside encoding domain",
                )
        return reject("?", "install contract", "seed signature or config mismatch")
    return route, key


def _classification_attr(field: Classification) -> str:
    index = f"operand_index = {field.operand_index}"
    if isinstance(field, SingletonClassification):
        return f"#tvm_ffi_api.singleton_classification<{index}>"
    if isinstance(field, TensorClassification):
        return (
            f"#tvm_ffi_api.tensor_classification<{index}, "
            f"include_dtype = {str(field.include_dtype).lower()}, divisibility = {field.divisibility}>"
        )
    return (
        f'#tvm_ffi_api.integer_classification<{index}, bucket = "{field.bucket}", '
        f"min_value = {field.min_value}, max_value = {field.max_value}, "
        f"lower_proven = {str(field.lower_proven).lower()}, upper_proven = {str(field.upper_proven).lower()}, "
        f"specialize_one = {str(field.specialize_one).lower()}, divisibility = {field.divisibility}, "
        f"abi_class = {str(field.abi_class).lower()}>"
    )


def function_route_attr(route):
    fields = ", ".join(map(_classification_attr, route.fields))
    return ir.Attribute.parse(
        f'#tvm_ffi_api.function_route<site = "{route.site}", fields = [{fields}]>'
    )


def emit_function_route_fallback(dispatch, operands, name, num_words):
    block = dispatch.regions[0].blocks.append(
        ir.IntegerType.get_signless(1), *([ir.IntegerType.get_signless(64)] * num_words)
    )
    with ir.InsertionPoint(block):
        learn, *words = (tvm_ffi.abi.to(arg) for arg in block.arguments)
        result = emit_fallback([*operands, learn, *words], name)
        tvm_ffi.api.DispatchYieldOp(result)


def emit_dynamic_hit_region(
    dispatch, dispatch_values, site, grid_catalog, layout_catalog
):
    """Select grid and parameter packing independently, borrowing the route lease."""
    ptr = ir.Type.parse("!llvm.ptr")
    i64 = ir.IntegerType.get_signless(64)
    result = dispatch.result.type
    block = dispatch.regions[1].blocks.append(ptr, *([i64] * 10), ptr, i64)
    fn, grid_id, abi_id, *metadata, lease, device = block.arguments

    def matches(value, index):
        return arith.cmpi(arith.CmpIPredicate.eq, value, arith.constant(i64, index))

    def reject():
        return tvm_ffi.monad.FailOp([result]).results[0]

    def choose(condition, yes, no):
        branch = scf.IfOp(condition, [result], has_else=True)
        with ir.InsertionPoint(branch.then_block):
            scf.yield_([yes()])
        with ir.InsertionPoint(branch.else_block):
            scf.yield_([no()])
        return branch.results[0]

    def launch(grid, specs, indexed=False):
        operands = []
        attributes = []
        for source, spec in specs:
            value = (
                constant(source[2])
                if isinstance(source, tuple)
                else dispatch_values[source]
            )
            if indexed or isinstance(source, tuple):
                # Routes validate indexed slots and layouts validate config
                # constants. Pack both directly into their physical widths.
                kind = dict(spec[1])["kind"]
                if kind in ("i8", "i16", "i32"):
                    if not isinstance(value.type, ir.IntegerType):
                        value = native(value)
                    if str(value.type) != kind:
                        value = arith.trunci(ir.Type.parse(kind), value)
            operands.append(value)
            # Dtype stays in the cold layout and classifier. The launch
            # only needs the physical parameter type and signedness.
            physical = tuple(kv for kv in spec[1] if kv[0] in ("kind", "is_unsigned"))
            attributes.append(specialization_attr(("variable", physical)))
        attrs = ir.ArrayAttr.get(attributes)
        args = (fn, *grid, *metadata, device, operands, attrs)
        if indexed:
            return tvm_ffi.api.dynamic_indexed_kernel_launch(result, lease, *args)
        return tvm_ffi.api.dynamic_kernel_launch(result, *args)

    def select_abi(grid):
        return choose(
            matches(abi_id, 0),
            lambda: launch(grid, layout_catalog.entries[0].params),
            lambda: choose(
                matches(abi_id, -1),
                lambda: launch(grid, layout_catalog.candidate_specs, indexed=True),
                reject,
            ),
        )

    def dimensions(entry):
        return [emit_grid_expr(expr, dispatch_values) for expr in entry]

    with ir.InsertionPoint(block):
        entries = grid_catalog.entries
        if len(entries) == 1:
            outcome = choose(
                matches(grid_id, 0), lambda: select_abi(dimensions(entries[0])), reject
            )
        else:
            i1 = ir.IntegerType.get_signless(1)
            switch = scf.IndexSwitchOp(
                [i64, i64, i64, i1],
                arith.index_cast(ir.IndexType.get(), grid_id),
                list(range(len(entries))),
            )
            with ir.InsertionPoint(switch.default_block):
                zero = arith.constant(i64, 0)
                scf.yield_([zero, zero, zero, arith.constant(i1, False)])
            for index, entry in enumerate(entries):
                with ir.InsertionPoint(switch.case_block(index)):
                    scf.yield_([*dimensions(entry), arith.constant(i1, True)])
            *grid, valid = switch.results
            outcome = choose(valid, lambda: select_abi(grid), reject)
        tvm_ffi.api.DispatchYieldOp(outcome)
