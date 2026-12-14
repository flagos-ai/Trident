# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Argument binding across the generated fast callable's guard failures."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from trident.backend import TridentGraphModule


class GuardMiss:
    def get_kind(self):
        return "GuardMiss"


class FastCallDefaultsTest(unittest.TestCase):
    def test_guard_miss_preserves_original_args(self):
        bias = torch.tensor(2.0)

        def function(x, tensor=bias, scalar=3):
            return x

        x = torch.tensor(1.0)
        for output_is_leaf in (False, True):
            for args in ((x,), (x, bias), (x, bias, 4)):
                with self.subTest(output_is_leaf=output_is_leaf, arity=len(args)):
                    owner = SimpleNamespace(
                        _signature=inspect.signature(function),
                        compile=Mock(return_value="recompiled"),
                        executor=Mock(),
                    )
                    native = Mock(return_value=GuardMiss())
                    fallback = Mock(return_value=GuardMiss())
                    with patch("trident.backend.Exception", GuardMiss):
                        fast = TridentGraphModule._build_fast_call(
                            owner, native, fallback, output_is_leaf
                        )
                        self.assertIsNotNone(fast)
                        self.assertEqual(fast(*args), "recompiled")
                    owner.compile.assert_called_once_with(*args)
                    invocation = native if output_is_leaf else fallback
                    invocation.assert_called_once_with(
                        x, bias, 4 if len(args) == 3 else 3
                    )
                    owner.executor.assert_not_called()

    def test_invalid_arity_uses_executor(self):
        def function(x, scalar=3):
            return x

        for args in ((), (1, 2, 3)):
            with self.subTest(arity=len(args)):
                owner = SimpleNamespace(
                    _signature=inspect.signature(function),
                    compile=Mock(),
                    executor=Mock(side_effect=TypeError("invalid arity")),
                )
                native = Mock()
                fallback = Mock()
                fast = TridentGraphModule._build_fast_call(
                    owner, native, fallback, True
                )
                with self.assertRaisesRegex(TypeError, "invalid arity"):
                    fast(*args)
                owner.executor.assert_called_once_with(*args)
                native.assert_not_called()
                fallback.assert_not_called()
                owner.compile.assert_not_called()
