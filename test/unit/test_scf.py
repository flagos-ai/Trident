# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""SCF builder compatibility with old and new LLVM Python bindings."""

import unittest
from unittest import mock

from trident.core import ir
from trident.core.dialects import func, scf
from trident.utils.scf import if_op
from trident.utils.values import constant, native

from test.support.ir import new_context


class SCFTest(unittest.TestCase):
    def test_if_op_keyword_compatibility(self) -> None:
        constructor = scf.IfOp

        def legacy(condition, results, *, hasElse=False):
            self.assertFalse(hasElse)
            return constructor(condition, results)

        def modern(condition, results, *, has_else=False):
            self.assertFalse(has_else)
            return constructor(condition, results)

        for builder in (legacy, modern):
            for has_else, has_result in ((False, False), (True, False), (True, True)):
                with (
                    self.subTest(
                        binding=builder.__name__,
                        has_else=has_else,
                        has_result=has_result,
                    ),
                    new_context(),
                    ir.Location.unknown(),
                ):
                    module = ir.Module.create()
                    result_types = (
                        [ir.IntegerType.get_signless(1)] if has_result else []
                    )
                    with ir.InsertionPoint(module.body):
                        function = func.FuncOp("test", ([], result_types))
                    with ir.InsertionPoint(function.add_entry_block()):
                        condition = native(constant(True))
                        with mock.patch.object(scf, "IfOp", builder):
                            branch = if_op(condition, result_types, has_else=has_else)
                        self.assertEqual(len(branch.regions[0].blocks), 1)
                        self.assertEqual(len(branch.regions[1].blocks), int(has_else))
                        self.assertEqual(
                            [value.type for value in branch.results], result_types
                        )
                        for region in branch.regions:
                            for block in region.blocks:
                                with ir.InsertionPoint(block):
                                    scf.yield_([condition] if has_result else [])
                        func.return_(branch.results)
                    self.assertTrue(module.operation.verify())
