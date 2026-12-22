# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from trident.codegen import (
    dump_alloc_split,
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


class AllocSplitCodegenTest(unittest.TestCase):
    def test_split_zeros_like_pattern(self) -> None:
        split = try_alloc_split_codegen(_zeros_like)
        self.assertIsNotNone(split)
        assert split is not None
        self.assertIn("torch.empty", split.public_source)
        self.assertNotIn("torch.empty", split.kernel_source)
        self.assertIn("out", split.kernel_source)
        self.assertIn(split.kernel_name, split.public_source)

        with tempfile.TemporaryDirectory() as tmp:
            path = dump_alloc_split(split, Path(tmp))
            self.assertTrue((path / "public.py").is_file())
            self.assertTrue((path / "kernel.py").is_file())
            manifest = (path / "manifest.json").read_text(encoding="utf-8")
            self.assertIn(split.kernel_name, manifest)


if __name__ == "__main__":
    unittest.main()