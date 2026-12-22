# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import unittest

import pytest
import torch

from test.support.cuda import assert_no_cuda_leak


class ZerosDispatchTest(unittest.TestCase):
    def test_flag_gems_zeros_reuses_specialization(self) -> None:
        pytest.importorskip("flag_gems")
        from flag_gems.ops.zeros import zeros

        def check() -> None:
            shape = (64, 64)
            dtype = torch.float16
            device = torch.device("cuda")
            zeros(shape, dtype=dtype, device=device)
            torch.cuda.synchronize()
            zeros(shape, dtype=dtype, device=device)
            torch.cuda.synchronize()
            self.assertEqual(len(zeros._sub_modules), 1)
            result = zeros.executor(shape, dtype=dtype, device=device)
            self.assertFalse(hasattr(result, "get_kind"))

        assert_no_cuda_leak(
            self, check, torch.device("cuda", torch.cuda.current_device())
        )


if __name__ == "__main__":
    unittest.main()