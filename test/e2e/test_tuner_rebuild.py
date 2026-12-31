# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Dynamo pruning must isolate candidates without losing tuning policy."""

import os
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
import trident
import triton
import triton.language as tl
from trident.triton_dispatch import compute_route_key

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
BLOCKS = (16, 32, 64, 128)


@triton.jit
def copy_p2(X, Y, M, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Y + i, tl.load(X + i, i < M, 0), i < M)


def gems():
    return pytest.importorskip("flag_gems.utils.libentry")


# A closure over a tuner would produce a local ID_MATCH guard.
kernel = None


def wrapper(x):
    y = torch.empty_like(x)
    m = x.shape[0]
    kernel[lambda meta: (triton.cdiv(m, meta["BLOCK"]),)](x, y, m)
    return y


def special(x):
    y = torch.empty_like(x)
    m = x.shape[0]
    kernel[lambda meta: (triton.cdiv(m, meta["BLOCK"]),)](x, y, m, num_warps=4)
    return y


def make_tuner(strategy, threshold):
    def prune(configs, named_args, **kwargs):
        if threshold == "constant":
            return configs[:1]
        return configs[:2] if named_args["M"] <= threshold else configs[2:]

    options = dict(
        configs=[triton.Config({"BLOCK": b}, num_warps=1) for b in BLOCKS],
        key=[] if strategy == "empty" else ["M"],
        prune_configs_by={"early_config_prune": prune} if threshold else None,
    )
    if strategy in ("log", "align32"):
        return gems().libtuner(**options, strategy=strategy)(copy_p2)
    return triton.autotune(**options)(copy_p2)


def exercise(strategy, sizes, threshold=128, override=False):
    original = make_tuner(strategy, threshold)
    compiled = trident.jit(special if override else wrapper)
    calls = []
    run = type(original).run

    def record(tuner, *args, **kwargs):
        calls.append(tuner)
        return run(tuner, *args, **kwargs)

    hosts = {}
    seen = set()
    for m in sizes:
        x = torch.arange(m, device="cuda", dtype=torch.float32)
        calls.clear()
        with (
            patch.object(type(original), "run", record),
            patch.object(sys.modules[__name__], "kernel", original),
        ):
            y = compiled(x)
        torch.testing.assert_close(y, x)
        blocks = BLOCKS
        if threshold == "constant":
            blocks = BLOCKS[:1]
        elif threshold:
            blocks = BLOCKS[:2] if m <= threshold else BLOCKS[2:]
        if blocks not in hosts:
            hosts[blocks] = compiled._dispatch_sites[-1]
        assert compiled._host_capture_count == compiled._host_jit_count == len(hosts)
        site = hosts[blocks]
        tuner = site.source_tuner
        assert type(tuner) is type(original)
        assert (tuner is original) == (not threshold and not override)
        assert tuner.keys == original.keys
        assert tuple(c.kwargs["BLOCK"] for c in tuner.configs) == blocks
        assert site.function_route_spec is not None
        bucket = m
        if strategy == "empty":
            bucket = None
        if strategy in ("log", "align32"):
            assert isinstance(tuner.cache, gems().ConfigCache)
            assert tuner.strategy == original.strategy
            bucket = (
                1 << (m - 1).bit_length()
                if strategy == "log"
                else triton.cdiv(m, 32) * 32
            )
            assert tuner.get_key({"M": m}) == (bucket,)
        route = (blocks, bucket, m % 16 == 0)
        assert calls == ([] if route in seen else [tuner])
        seen.add(route)
        routes = site.active_function_version.routes
        assert (
            len(routes)
            == site.fallback_call_count + 1
            == sum(s[0] == blocks for s in seen)
        )
        key = compute_route_key(site.function_route_spec, (x, y, m))
        spec = routes[key].spec
        block = dict(spec.constexprs)["BLOCK"]
        assert block in blocks
        assert spec.grid == site.grids[blocks.index(block)]
        assert spec.block == (128 if override else 32, 1, 1)
        if calls:
            assert tuner.best_config.kwargs["BLOCK"] == block
    return compiled


@pytest.mark.parametrize("strategy", ["native", "empty", "log", "align32"])
def test_bucket_replay(strategy):
    compiled = exercise(strategy, (49, 50, 81, 81, 49))
    tuner = compiled._dispatch_sites[0].source_tuner
    if strategy == "native":
        assert {key[0] for key in tuner.cache} == {49, 50, 81}
    elif strategy == "empty":
        assert len(tuner.cache) == 1


@pytest.mark.parametrize(
    "threshold,sizes",
    [
        (128, (113, 127, 129, 145, 113, 129)),
        (128, (145, 129, 127, 113, 145, 127)),
        (128, (112, 128, 144, 128, 144)),
        (192, (145, 192, 193, 145, 193)),
        ("constant", (113, 145, 113)),
        (None, (113, 145, 113)),
    ],
)
@pytest.mark.parametrize("strategy", ["native", "log", "align32"])
def test_shape_guards(strategy, threshold, sizes):
    exercise(strategy, sizes, threshold)


def test_traceable_pruning_splits_hosts():
    exercise("native", (49, 145))


def test_single_graph_guard():
    compiled = exercise("native", (127,))
    x = torch.arange(127, device="cuda", dtype=torch.float32)
    gm = getattr(compiled, "_trident_kernel", compiled)
    if gm is compiled:
        torch.testing.assert_close(gm.executor(x), x)
        assert gm.executor(torch.empty(129, device="cuda")).get_kind() == "GuardMiss"
    else:
        out = torch.empty_like(x)
        torch.testing.assert_close(gm.executor(x, out), x)
        x129 = torch.empty(129, device="cuda")
        assert gm.executor(x129, torch.empty_like(x129)).get_kind() == "GuardMiss"


@pytest.mark.parametrize("strategy", ["native", "log", "align32"])
def test_special_kwargs(strategy):
    exercise(strategy, (49, 81, 145, 49), override=True)


def test_bare_special_kwargs():
    @trident.jit
    def wrapper(x):
        y = torch.empty_like(x)
        copy_p2[(1,)](x, y, x.numel(), BLOCK=64, num_warps=4)
        return y

    for m in (49, 50):
        x = torch.arange(m, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(wrapper(x), x)
    assert len(wrapper._dispatch_sites) == 1
    site = wrapper._dispatch_sites[0]
    assert site.source_tuner is None
    assert site.seed_spec is not None
    assert site.seed_spec.block == (4 * site.seed_spec.warp_size, 1, 1)
    assert site.fallback_call_count == 0
    unaligned = torch.arange(50, device="cuda", dtype=torch.float32)[1:]
    for _ in range(2):
        torch.testing.assert_close(wrapper(unaligned), unaligned)
    assert site.fallback_call_count == 1
    assert wrapper._host_jit_count == 1
    assert wrapper._host_capture_count == 1
    assert len(site.active_function_version.routes) == 2
    assert "tvm_ffi_api.triton_dispatch" in str(wrapper._sub_modules[0])
    assert "tvm_ffi_api.kernel_launch" not in str(wrapper._sub_modules[0])


def test_persistent_same_bucket(tmp_path):
    gems()
    env = dict(
        os.environ,
        FLAGGEMS_CACHE_DIR=str(tmp_path),
        PYTHONPATH=os.pathsep.join(sys.path),
    )
    for phase in ("cold", "restart"):
        subprocess.run([sys.executable, __file__, phase], check=True, env=env)


if __name__ == "__main__":
    for strategy in ("log", "align32"):
        # Give each strategy an independent cold table for the same kernel.
        order = (111, 113) if sys.argv[1] == "cold" else (113, 111)
        compiled = exercise(
            strategy, order * 2, threshold=112, override=strategy == "align32"
        )
        tuners = [site.source_tuner for site in compiled._dispatch_sites]
        assert len({t.config_table_name for t in tuners}) == 2
        for t in tuners:
            assert t.get_key({"M": 111}) == t.get_key({"M": 113}) == (128,)
            assert hasattr(t, "configs_timings") == (sys.argv[1] == "cold")
