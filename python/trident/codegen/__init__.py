# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Source-level codegen used before Trident compilation."""

from .alloc_split import (
    ALLOC_SPLIT_NA_MARKER,
    AllocSplitResult,
    alloc_split_enabled,
    codegen_dump_dir,
    dump_alloc_split,
    dump_alloc_split_unavailable,
    try_alloc_split_codegen,
)

__all__ = [
    "ALLOC_SPLIT_NA_MARKER",
    "AllocSplitResult",
    "alloc_split_enabled",
    "codegen_dump_dir",
    "dump_alloc_split",
    "dump_alloc_split_unavailable",
    "try_alloc_split_codegen",
]
