# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Scoped policy preservation during recursive Dynamo normalization."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl
from torch._dynamo.variables.functions import DynamoTritonHOPifier
from triton.runtime import autotuner

from trident.importer import _triton_source
from trident.triton_dispatch import (
    _REBUILT_TUNERS,
    _SOURCE_TUNERS,
    _is_supported_libtuner,
    capture_triton_tuners,
)


@triton.jit
def kernel(X, M, BLOCK: tl.constexpr):
    tl.store(X, M + BLOCK)


def prune(configs, named_args, **kwargs):
    return configs[:1] if named_args["M"] <= 128 else configs[1:]


def native(**kwargs):
    return triton.autotune(
        [triton.Config({"BLOCK": b}) for b in (16, 32)],
        ["M"],
        **kwargs,
    )(kernel)


def export(entry, *, direct=False, **opts):
    def launch(x):
        if direct:
            entry.run(x, x.shape[0], grid=(1,), warmup=False, **opts)
        else:
            entry[(1,)](x, x.shape[0], **opts)
        return x

    # Trace the HOP on CPU-only test hosts without initializing a driver.
    with (
        patch("torch.utils._triton.has_triton", return_value=True),
        capture_triton_tuners(),
    ):
        gm, _ = torch._dynamo.export(launch, aten_graph=True)(torch.empty(49))
    node = next(n for n in gm.graph.nodes if "triton_kernel_wrapper" in str(n.target))
    return _triton_source(node)


def test_native_without_flag_gems():
    subprocess.run([sys.executable, __file__], check=True)


@pytest.mark.parametrize(
    "options",
    [{"reset_to_zero": ["X"]}, {"pre_hook": lambda kwargs, reset_only=False: None}],
)
def test_pruning_preserves_reset_only_hook(options):
    tuner = native(prune_configs_by={"early_config_prune": prune}, **options)
    wrapped, source = export(tuner)
    assert wrapped not in _REBUILT_TUNERS
    assert source is tuner
    assert tuner.early_config_prune is prune


def test_single_config_skips_pruning():
    calls = []
    replacement = triton.Config({"BLOCK": 32})

    def swap(configs, named_args, **kwargs):
        calls.append(True)
        return [replacement]

    tuner = triton.autotune(
        [triton.Config({"BLOCK": 16})],
        ["M"],
        prune_configs_by={"early_config_prune": swap},
    )(kernel)
    wrapped, source = export(tuner)
    assert not calls
    assert wrapped not in _REBUILT_TUNERS
    assert source is tuner
    assert tuner.early_config_prune is swap
    assert tuner.configs[0].kwargs["BLOCK"] == 16


def test_empty_pruning_result_fails_export():
    def discard_all(configs, named_args, **kwargs):
        return []

    tuner = native(prune_configs_by={"early_config_prune": discard_all})
    # Dynamo can wrap exceptions raised during tracing.
    with pytest.raises((ValueError, torch._dynamo.exc.InternalTorchDynamoError)) as exc:
        export(tuner)
    error = exc.value
    if isinstance(error, torch._dynamo.exc.InternalTorchDynamoError):
        error = error.__context__
    assert isinstance(error, ValueError)
    assert str(error).startswith("early_config_prune returned no configs")


def test_direct_run_without_pruning():
    wrapped, _ = export(native(), direct=True, num_warps=4)
    assert wrapped in _REBUILT_TUNERS
    assert wrapped.keys == ["M"]
    assert all(config.num_warps == 4 for config in wrapped.configs)


def test_recursive_rebuild_and_independent_nested_failure():
    policy = {"early_config_prune": prune}
    outer = native(prune_configs_by=policy, restore_value=["X"], do_bench=object())
    outer.best_config = outer.configs[0]
    outer.nargs = {"M": 12}
    inner = native(prune_configs_by={"perf_model": int})
    factory = autotuner.autotune

    def trace(self, variable):
        source = variable.kernel
        if source is inner:
            assert source.perf_model is None
            wrapped = autotuner.autotune(inner.configs, [])(kernel)
            assert wrapped not in _REBUILT_TUNERS
            assert _SOURCE_TUNERS[wrapped] is inner
            assert wrapped.perf_model is int
            raise ValueError("nested export")
        if source is outer:
            intermediate = autotuner.autotune(outer.configs, [], policy)(kernel)
            assert intermediate.early_config_prune is prune
            return self.call_triton_kernel(SimpleNamespace(kernel=intermediate))
        with pytest.raises(ValueError, match="nested export"):
            self.call_triton_kernel(SimpleNamespace(kernel=inner))
        assert inner.perf_model is int
        return autotuner.autotune(source.configs[1:], key=[])(kernel)

    with patch.object(DynamoTritonHOPifier, "call_triton_kernel", trace):
        with capture_triton_tuners():
            final = DynamoTritonHOPifier().call_triton_kernel(
                SimpleNamespace(kernel=outer, kernel_source=object())
            )
            assert native() not in _REBUILT_TUNERS
    assert autotuner.autotune is factory
    assert final in _REBUILT_TUNERS
    assert _SOURCE_TUNERS[final] is outer
    assert final.keys == ["M"] and final.keys is not outer.keys
    assert final.configs == outer.configs[1:]
    assert final.early_config_prune is None
    assert final.do_bench is outer.do_bench
    assert final.restore_value == ["X"]
    assert final.post_hook is not outer.post_hook
    assert not hasattr(final, "best_config") and not hasattr(final, "nargs")


def test_unsupported_sources():
    class Unknown(autotuner.Autotuner):
        pass

    configs = [triton.Config({"BLOCK": 16})]
    custom = Unknown(
        kernel,
        kernel.arg_names,
        configs,
        ["M"],
        None,
        None,
        prune_configs_by={"early_config_prune": prune},
    )
    heuristics = triton.heuristics({"BLOCK": lambda args: 16})(kernel)
    heuristic_tuner = triton.autotune([triton.Config({})], ["M"])(heuristics)
    for entry in (
        custom,
        heuristic_tuner,
        native(prune_configs_by={"perf_model": int}),
    ):
        wrapped, source = export(entry, num_warps=4)
        assert wrapped not in _REBUILT_TUNERS
        assert source is entry
    assert custom.early_config_prune is prune
    wrapped, source = export(native(prune_configs_by={"early_config_prune": prune}))
    assert wrapped is source and wrapped in _REBUILT_TUNERS


def test_libtuner_eligibility(monkeypatch):
    class Lib(autotuner.Autotuner):
        pass

    monkeypatch.setitem(
        sys.modules, "flag_gems.utils.libentry", SimpleNamespace(LibTuner=Lib)
    )
    source = Lib(kernel, kernel.arg_names, [], ["M"], None, None)
    source.strategy = [None]
    assert _is_supported_libtuner(source)
    for name, value in (
        ("strict_early_config_prune", True),
        ("_run_mode", "pretune"),
        ("shared_config_pre_hook", SimpleNamespace(calls=[int])),
        ("configs", [triton.Config({}, pre_hook=int)]),
        ("strategy", [int]),
        ("strategy", []),
    ):
        with patch.object(source, name, value, create=True):
            assert not _is_supported_libtuner(source)


if __name__ == "__main__":
    assert "flag_gems" not in sys.modules
    for options in ({"BLOCK": 16}, {"BLOCK": 16, "num_warps": 4}):
        wrapped, source = export(kernel, **options)
        assert source is None and wrapped not in _REBUILT_TUNERS
    tuner = native()
    assert export(tuner) == (tuner, tuner)
    wrapped, source = export(native(prune_configs_by={"early_config_prune": prune}))
    assert wrapped is source and type(source) is autotuner.Autotuner
    assert source.keys == ["M"] and len(source.configs) == 1
    assert "flag_gems" not in sys.modules
