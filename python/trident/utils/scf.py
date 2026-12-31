# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""SCF builders shared across LLVM Python binding versions."""

from __future__ import annotations

from collections.abc import Sequence

from trident.core import ir
from trident.core.dialects import scf


def if_op(
    condition: ir.Value, result_types: Sequence[ir.Type], *, has_else: bool = False
) -> scf.IfOp:
    """Build an if without depending on the hasElse/has_else keyword spelling."""
    branch = scf.IfOp(condition, result_types)
    if has_else:
        # Both bindings create an empty else region by default. Populate it
        # explicitly, just as their version-specific constructors do.
        branch.regions[1].blocks.append()
    return branch
