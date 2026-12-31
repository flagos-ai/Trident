# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from trident.codegen import (
    ALLOC_SPLIT_NA_MARKER,
    dump_alloc_split,
    dump_alloc_split_unavailable,
    try_alloc_split_codegen,
)


def _zeros_like(
    size,
    *,
    dtype=None,
    device=None,
):
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device("cpu")
    out = torch.empty(size, device=device, dtype=dtype)
    return out.fill_(0)


def _keep_decorator(fn):
    return fn


@_keep_decorator
def _zeros_like_decorated(
    size,
    *,
    dtype=None,
    device=None,
):
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device("cpu")
    out = torch.empty(size, device=device, dtype=dtype)
    return out.fill_(0)


_LATE_BOUND_SCALE = 1


def _late_bound_add(x):
    out = torch.empty_like(x)
    out.copy_(x * _LATE_BOUND_SCALE)
    return out


class AllocSplitCodegenTest(unittest.TestCase):
    def test_split_zeros_like_pattern(self) -> None:
        split = try_alloc_split_codegen(_zeros_like)
        assert split is not None
        torch.testing.assert_close(split.public_fn((2,)), torch.zeros(2))
        with tempfile.TemporaryDirectory() as tmp:
            path = dump_alloc_split(split, Path(tmp))
            self.assertEqual(path.read_text(), split.merged_dump_source())

    def test_dump_keeps_main_function_decorator(self) -> None:
        split = try_alloc_split_codegen(_zeros_like_decorated)
        assert split is not None
        self.assertIn("@_keep_decorator", split.public_source)
        self.assertNotIn("@_keep_decorator", split.kernel_source)
        self.assertTrue(callable(split.public_fn))
        torch.testing.assert_close(split.public_fn((2,)), torch.zeros(2))

    def test_skips_split_when_prelude_computes_metadata_before_empty(self) -> None:
        def _embedding_like(weight, indices):
            m = indices.numel()
            n = weight.shape[-1]
            out = torch.empty((m, n), device=indices.device, dtype=weight.dtype)
            return out

        self.assertIsNone(try_alloc_split_codegen(_embedding_like))

    def test_dump_unavailable_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = dump_alloc_split_unavailable("embedding", Path(tmp))
            self.assertEqual(path.read_text(encoding="utf-8"), ALLOC_SPLIT_NA_MARKER)

    def test_skips_split_for_unregistered_dynamic_module(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mod_path = Path(tmp) / "_unregistered_alloc_split_mod.py"
            mod_path.write_text(
                "import torch\n"
                "def dyn_op(x):\n"
                "    out = torch.empty_like(x)\n"
                "    return out.zero_()\n",
                encoding="utf-8",
            )
            mod_name = "_unregistered_alloc_split_mod_not_in_sys_modules"
            self.assertNotIn(mod_name, sys.modules)
            spec = importlib.util.spec_from_file_location(mod_name, mod_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertIsNone(try_alloc_split_codegen(mod.dyn_op))

    def test_kernel_fn_shares_live_module_globals(self) -> None:
        global _LATE_BOUND_SCALE
        split = try_alloc_split_codegen(_late_bound_add)
        assert split is not None
        self.assertIs(split.kernel_fn.__globals__, _late_bound_add.__globals__)
        prev = _LATE_BOUND_SCALE
        try:
            _LATE_BOUND_SCALE = 3
            x = torch.tensor([1.0, 2.0])
            torch.testing.assert_close(split.public_fn(x), x * 3)
        finally:
            _LATE_BOUND_SCALE = prev


if __name__ == "__main__":
    unittest.main()
