# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
