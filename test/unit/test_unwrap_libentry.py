# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import unittest

from trident.codegen.source import (
    bind_unwrapped_triton_kernels,
    unwrap_libentry_kernel,
)


class _FakeJit:
    pass


class _FakeLibEntry:
    def __init__(self, fn: object) -> None:
        self.fn = fn
        self.jit_function = fn


def _launch(kernel: object) -> object:
    return kernel


class UnwrapLibentryTest(unittest.TestCase):
    def test_unwrap_libentry_kernel(self) -> None:
        jit = _FakeJit()
        wrapped = _FakeLibEntry(jit)
        self.assertIs(unwrap_libentry_kernel(wrapped), jit)
        self.assertIs(unwrap_libentry_kernel(jit), jit)

    def test_bind_does_not_mutate_module_globals(self) -> None:
        jit = _FakeJit()
        wrapped = _FakeLibEntry(jit)
        globals_ = _launch.__globals__
        previous = globals_.get("_TEST_LIBENTRY_KERNEL")
        globals_["_TEST_LIBENTRY_KERNEL"] = wrapped
        try:

            def launch() -> object:
                return _TEST_LIBENTRY_KERNEL  # noqa: F821

            rebound = bind_unwrapped_triton_kernels(launch)
            self.assertIs(rebound.__globals__["_TEST_LIBENTRY_KERNEL"], jit)
            self.assertIs(globals_["_TEST_LIBENTRY_KERNEL"], wrapped)
            self.assertIs(rebound(), jit)
        finally:
            if previous is None:
                globals_.pop("_TEST_LIBENTRY_KERNEL", None)
            else:
                globals_["_TEST_LIBENTRY_KERNEL"] = previous


if __name__ == "__main__":
    unittest.main()
