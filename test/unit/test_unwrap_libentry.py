# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import unittest

from trident.codegen.source import (
    bind_unwrapped_triton_kernels,
    strip_libentry_decorators_from_source,
    try_libentry_strip_codegen,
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


def libentry():
    def decorator(fn):
        wrapped = _FakeLibEntry(fn)
        wrapped.fn = fn
        wrapped.jit_function = fn
        return wrapped

    return decorator


@libentry()
def _TEST_DUMP_KERNEL(x):
    return x


def _launch_dump_kernel(x):
    return _TEST_DUMP_KERNEL(x)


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

    def test_strip_libentry_decorators_from_source(self) -> None:
        source = (
            "@libentry()\n"
            "@triton.jit\n"
            "def embedding_kernel(x):\n"
            "    return x\n"
        )
        stripped = strip_libentry_decorators_from_source(source)
        self.assertNotIn("libentry", stripped)
        self.assertIn("@triton.jit", stripped)
        self.assertIn("def embedding_kernel", stripped)

    def test_codegen_executes_kernel_without_libentry(self) -> None:
        generated = try_libentry_strip_codegen(_launch_dump_kernel)
        self.assertIsNotNone(generated)
        assert generated is not None
        self.assertNotIn("@libentry", generated.dump_source)
        self.assertIn("def _TEST_DUMP_KERNEL", generated.dump_source)
        self.assertIn("def _launch_dump_kernel", generated.dump_source)
        self.assertIsInstance(_TEST_DUMP_KERNEL, _FakeLibEntry)
        self.assertTrue(callable(generated.fn.__globals__["_TEST_DUMP_KERNEL"]))
        self.assertNotIsInstance(
            generated.fn.__globals__["_TEST_DUMP_KERNEL"], _FakeLibEntry
        )
        self.assertEqual(generated.fn(3), 3)


if __name__ == "__main__":
    unittest.main()
