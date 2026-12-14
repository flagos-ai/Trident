# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT
"""Resolve cold kernel plans; warm dispatch stays in the C++ runtime."""

from __future__ import annotations

import inspect
import struct
import threading
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import triton
import tvm_ffi as runtime


_CAPTURED_TUNERS: weakref.WeakKeyDictionary[Any, list[Any]] = (
    weakref.WeakKeyDictionary()
)


# Recursive HOPifier calls synthesize tuners while folding heuristics/options.
_CAPTURE_STATE = threading.local()
_SOURCE_TUNERS: weakref.WeakKeyDictionary[Any, weakref.ReferenceType[Any]] = (
    weakref.WeakKeyDictionary()
)


def capture_tuner_stack() -> list[Any]:
    if not hasattr(_CAPTURE_STATE, "stack"):
        _CAPTURE_STATE.stack = []
    return _CAPTURE_STATE.stack


def record_tuner_lineage(tuner: Any, source: Any) -> None:
    if (
        isinstance(tuner, triton.runtime.Autotuner)
        and isinstance(source, triton.runtime.Autotuner)
        and tuner is not source
        and unwrap(tuner) is unwrap(source)
    ):
        _SOURCE_TUNERS[tuner] = weakref.ref(source)


def resolve_source_tuner(tuner: Any) -> Any | None:
    """Return the recorded source tuner, or None when lineage is unavailable."""
    ref = _SOURCE_TUNERS.get(tuner)
    return ref() if ref is not None else None


def _unique_source_candidate(tuner: Any) -> Any | None:
    """Recover a source only when exactly one distinct candidate exists."""
    if not isinstance(tuner, triton.runtime.Autotuner) or getattr(tuner, "keys", None):
        return None
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    jit = unwrap(tuner)
    candidates = {
        id(c): c
        for c in list(kernel_side_table.id_to_kernel.values())
        if isinstance(c, triton.runtime.Autotuner)
        and c is not tuner
        and unwrap(c) is jit
        and getattr(c, "keys", None)
    }
    candidates.update(
        (id(c), c)
        for ref in _CAPTURED_TUNERS.get(jit, [])
        if (c := ref()) is not None and c is not tuner and getattr(c, "keys", None)
    )
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def _configs_equivalent(lhs: Sequence[Any], rhs: Sequence[Any]) -> bool:
    return len(lhs) == len(rhs) and all(
        a.all_kwargs() == b.all_kwargs()
        and getattr(a, "pre_hook", None) == getattr(b, "pre_hook", None)
        for a, b in zip(lhs, rhs)
    )


def remember_tuner(tuner: Any) -> None:
    if isinstance(tuner, triton.runtime.Autotuner):
        jit = unwrap(tuner)
        refs = _CAPTURED_TUNERS.setdefault(jit, [])
        if not any(r() is tuner for r in refs):
            refs.append(weakref.ref(tuner))


def _destroy_kernel_plan_table(plan_id: int) -> None:
    runtime.get_global_func("trident.runtime.destroy_kernel_plan_table")(plan_id)


def _consume_kernel_plan_error() -> str:
    fn = runtime.get_global_func(
        "trident.runtime.consume_kernel_plan_error", allow_missing=True
    )
    return str(fn()) if fn is not None else ""


def unwrap(function: Any) -> Any:
    while not isinstance(function, triton.JITFunction):
        function = function.fn
    return function


def _signed_bits(value: int) -> int:
    return ((int(value) + (1 << 63)) % (1 << 64)) - (1 << 63)


class KernelPlanResolver:
    def __init__(
        self,
        raw_function: Any,
        runtime_names: list[str],
        constant_args: dict[str, Any],
        config_to_grid_idx: list[int],
        num_grids: int,
    ):
        self.raw_function = raw_function
        self.jit_fn = unwrap(raw_function)
        self.runtime_names = runtime_names
        self.runtime_indices = {name: i for i, name in enumerate(runtime_names)}
        self.constant_args = constant_args
        self.config_to_grid_idx = config_to_grid_idx
        self._retained_kernels: list[Any] = []
        source = resolve_source_tuner(raw_function)
        if source is None:
            source = _unique_source_candidate(raw_function)
        if source is not None and source is not raw_function:
            if _configs_equivalent(
                getattr(raw_function, "configs", ()), getattr(source, "configs", ())
            ):
                raw_function = source
                self.raw_function = source
            else:
                # Keep synthesized configs whose kwargs include folded heuristics.
                for name in (
                    "keys",
                    "strategy",
                    "reset_to_zero",
                    "restore_value",
                    "pre_hook",
                    "post_hook",
                    "early_config_prune",
                    "perf_model",
                    "configs_top_k",
                    "user_defined_pre_hook",
                    "user_defined_post_hook",
                    "do_bench",
                    "use_cuda_graph",
                    "shared_config_pre_hook",
                ):
                    if hasattr(source, name):
                        value = getattr(source, name)
                        setattr(
                            raw_function, name, list(value) if name == "keys" else value
                        )
                raw_function.cache.clear()
        configs = getattr(self.raw_function, "configs", [])
        self._config_keys = tuple(sorted(configs[0].kwargs)) if configs else ()
        self._config_lookup = {}
        if configs and all(
            tuple(sorted(c.kwargs)) == self._config_keys for c in configs
        ):
            try:
                for i, c in enumerate(configs):
                    self._config_lookup.setdefault(
                        tuple(c.kwargs[k] for k in self._config_keys), i
                    )
            except TypeError:
                self._config_lookup.clear()
        tuner_keys = list(getattr(raw_function, "keys", ()) or ())
        strategy = getattr(raw_function, "strategy", None)
        specs = []
        for p in self.jit_fn.params:
            if p.name in self.runtime_indices:
                specs.extend(
                    [
                        int(p.is_constexpr),
                        int(p.do_not_specialize),
                        int(p.do_not_specialize_on_alignment),
                    ]
                )
        keys = []
        for i, name in enumerate(tuner_keys):
            if name not in self.runtime_indices:
                continue
            s = strategy[i] if strategy is not None and i < len(strategy) else None
            label = s if isinstance(s, str) else getattr(s, "__name__", "")
            kind = (
                1
                if label in ("log", "log2_strategy", "log_strategy")
                else 2
                if label in ("align32", "align32_strategy")
                else 0
            )
            keys.extend([self.runtime_indices[name], kind])
        ref = weakref.ref(self)

        def resolve(device: int, args: Any, grids: Any) -> Any:
            owner = ref()
            if owner is None:
                raise RuntimeError("kernel plan resolver has expired")
            return owner.resolve(device, args, grids)

        self.plan_id = runtime.get_global_func(
            "trident.runtime.create_kernel_plan_table"
        )(len(runtime_names), specs, keys, num_grids, resolve)
        self._finalizer = weakref.finalize(
            self, _destroy_kernel_plan_table, self.plan_id
        )

    def resolve(self, device: int, ffi_args: Any, flat_grids: Any) -> Any:
        py_args = [
            torch.from_dlpack(x) if type(x) is runtime.Tensor else x for x in ffi_args
        ]
        all_args = {
            **dict(zip(self.runtime_names, py_args, strict=True)),
            **self.constant_args,
        }
        remaining = dict(all_args)
        positional = []
        for name in self.jit_fn.arg_names:
            if name not in remaining:
                break
            positional.append(remaining.pop(name))
        tuner = self.raw_function
        if isinstance(tuner, triton.runtime.Autotuner):

            def grid(meta: Mapping[str, Any]) -> tuple[int, int, int]:
                try:
                    index = self._config_lookup.get(
                        tuple(meta.get(k) for k in self._config_keys)
                    )
                except TypeError:
                    index = None
                if index is None:
                    index = next(
                        i
                        for i, cfg in enumerate(tuner.configs)
                        if all(meta.get(k) == v for k, v in cfg.kwargs.items())
                    )
                g = self.config_to_grid_idx[index]
                return tuple(int(flat_grids[3 * g + j]) for j in range(3))
        else:
            grid = tuple(int(flat_grids[j]) for j in range(3))
        knobs = triton.knobs.autotuning
        has_aabs = hasattr(knobs, "adjust_block_size")
        previous = getattr(knobs, "adjust_block_size", None)
        try:
            if has_aabs:
                knobs.adjust_block_size = False
            with torch.cuda.device(int(device)):
                kernel = tuner[grid](*positional, **remaining)
                best = getattr(tuner, "best_config", None)
                if not isinstance(kernel, triton.compiler.CompiledKernel):
                    cache, key_cache, _, _, binder = self.jit_fn.device_caches[
                        int(device)
                    ]
                    _, specialization, options = binder(
                        **all_args,
                        **({} if best is None else best.all_kwargs()),
                        debug=all_args.get("debug", self.jit_fn.debug)
                        or triton.knobs.runtime.debug,
                        instrumentation_mode=triton.knobs.compilation.instrumentation_mode,
                    )
                    kernel = cache[
                        triton.runtime.jit.compute_cache_key(
                            key_cache, specialization, options
                        )
                    ]
                kernel._init_handles()
                self._retained_kernels.append(kernel)
        finally:
            if isinstance(tuner, triton.runtime.Autotuner):
                tuner.nargs = None
            if has_aabs:
                knobs.adjust_block_size = previous
        best = getattr(tuner, "best_config", None)
        grid_index = (
            self.config_to_grid_idx[
                next(
                    i
                    for i, c in enumerate(tuner.configs)
                    if c is best or c == best or c.all_kwargs() == best.all_kwargs()
                )
            ]
            if isinstance(tuner, triton.runtime.Autotuner) and best is not None
            else 0
        )
        kinds = {
            "i1": 2,
            "u1": 2,
            "i8": 1,
            "u8": 2,
            "i16": 3,
            "u16": 4,
            "i32": 5,
            "u32": 6,
            "i64": 7,
            "u64": 8,
            "fp16": 9,
            "bf16": 10,
            "fp32": 11,
            "fp64": 12,
        }
        defaults = {
            p.name: p.default
            for p in self.jit_fn.params
            if p.default is not inspect.Parameter.empty
        }
        compiled_constants = {}
        for path, value in getattr(kernel.src, "constants", {}).items():
            if isinstance(path, tuple) and len(path) == 1:
                compiled_constants[self.jit_fn.arg_names[path[0]]] = value
            elif isinstance(path, str):
                compiled_constants[path] = value
        fixed = {
            **defaults,
            **compiled_constants,
            **all_args,
            **({} if best is None else best.all_kwargs()),
        }
        signature = kernel.src.signature
        num_ctas = int(getattr(kernel.metadata, "num_ctas", 1))
        cluster_dims = getattr(kernel.metadata, "cluster_dims", None)
        shared_pre_hook = getattr(tuner, "shared_config_pre_hook", None)
        requires_python = bool(
            shared_pre_hook is not None
            or (best is not None and best.pre_hook is not None)
            or (
                cluster_dims is not None
                and tuple(int(dim) for dim in cluster_dims) != (num_ctas, 1, 1)
            )
            or any(
                getattr(kernel.metadata, name, 0)
                for name in (
                    "global_scratch_size",
                    "profile_scratch_size",
                    "tensordesc_meta",
                )
            )
            or any(
                bool(hook.calls)
                if isinstance(hook, triton.knobs.HookChain)
                else hook is not None
                for hook in (
                    triton.knobs.runtime.launch_enter_hook,
                    triton.knobs.runtime.launch_exit_hook,
                )
            )
            or any(
                t != "constexpr"
                and not (isinstance(t, str) and (t.startswith("*") or t in kinds))
                for t in signature.values()
            )
        )
        bindings = []
        for name, ty in signature.items():
            if ty == "constexpr":
                continue
            if not isinstance(ty, str) or not (ty.startswith("*") or ty in kinds):
                continue
            kind = 0 if ty.startswith("*") else kinds[ty]
            index = self.runtime_indices.get(name, -1)
            bits = 0
            if index < 0:
                val = fixed[name]
                bits = (
                    struct.unpack("<q", struct.pack("<d", float(val)))[0]
                    if kind >= 9
                    else _signed_bits(
                        0 if val is None else val.data_ptr() if kind == 0 else int(val)
                    )
                )
            bindings.extend([index, kind, bits])
        callback = None
        if requires_python:
            # Capture metadata and kernels, never this invocation's input tensors.
            names = self.runtime_names.copy()
            constants = dict(self.constant_args)
            config_args = {} if best is None else best.all_kwargs()
            pre_hook = None if best is None else best.pre_hook
            arg_names = self.jit_fn.arg_names.copy()

            def python_launch(dev: int, args: Any, gx: int, gy: int, gz: int) -> None:
                values = {
                    **defaults,
                    **compiled_constants,
                    **dict(
                        zip(
                            names,
                            [
                                torch.from_dlpack(x) if type(x) is runtime.Tensor else x
                                for x in args
                            ],
                            strict=True,
                        )
                    ),
                    **constants,
                    **config_args,
                }
                with torch.cuda.device(int(dev)):
                    if shared_pre_hook is not None:
                        shared_pre_hook(values)
                    elif pre_hook is not None:
                        pre_hook(values)
                    # Triton 3.6 passes all bound values, including constexprs.
                    kernel[(int(gx), int(gy), int(gz))](
                        *(values[name] for name in arg_names)
                    )

            callback = python_launch
        return [
            _signed_bits(kernel.function),
            grid_index,
            kernel.metadata.num_warps * kernel.metadata.warp_size,
            num_ctas,
            kernel.metadata.shared,
            bool(getattr(kernel.metadata, "launch_cooperative_grid", False)),
            bool(getattr(kernel.metadata, "launch_pdl", False)),
            requires_python,
            callback,
            bindings,
        ]
