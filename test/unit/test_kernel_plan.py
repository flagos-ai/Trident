# Part of the Trident project, under the MIT License.
# SPDX-License-Identifier: MIT

"""Source tuner lookup preserves explicit lineage and rejects ambiguity."""

import gc
import unittest
import weakref
from unittest.mock import Mock, patch

import triton
import triton.language as tl
from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

from trident import kernel_plan


@triton.jit
def source_kernel(X, N, BLOCK: tl.constexpr):
    pass


def make_tuner(keys):
    return triton.autotune(configs=[triton.Config({"BLOCK": 16})], key=keys)(
        source_kernel
    )


class SourceTunerLookupTest(unittest.TestCase):
    def test_no_lineage_returns_none_even_with_unique_candidate(self):
        source = make_tuner(["N"])
        synthesized = make_tuner([])
        with (
            patch.object(kernel_side_table, "id_to_kernel", {0: source, 1: source}),
            patch.object(kernel_plan, "_CAPTURED_TUNERS", weakref.WeakKeyDictionary()),
        ):
            self.assertIsNone(kernel_plan.resolve_source_tuner(synthesized))
            self.assertIs(kernel_plan._unique_source_candidate(synthesized), source)
            self.assertIsNone(kernel_plan.resolve_source_tuner(source))

    def test_explicit_lineage_wins_over_ambiguous_candidates(self):
        source = make_tuner(["N"])
        other = make_tuner(["N"])
        synthesized = make_tuner([])
        kernel_plan.record_tuner_lineage(synthesized, source)
        with (
            patch.object(kernel_side_table, "id_to_kernel", {0: source, 1: other}),
            patch.object(kernel_plan, "_CAPTURED_TUNERS", weakref.WeakKeyDictionary()),
        ):
            self.assertIs(kernel_plan.resolve_source_tuner(synthesized), source)
            self.assertIsNone(kernel_plan._unique_source_candidate(synthesized))

    def test_expired_lineage_returns_none(self):
        synthesized = make_tuner([])
        source = make_tuner(["N"])
        kernel_plan.record_tuner_lineage(synthesized, source)
        source_ref = weakref.ref(source)
        del source
        gc.collect()
        self.assertIsNone(source_ref())
        self.assertIsNone(kernel_plan.resolve_source_tuner(synthesized))


class LibTunerLike(triton.runtime.Autotuner):
    def run(self, *args, **kwargs):
        return super().run(*args, **kwargs)


class SourceTunerConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(
                kernel_plan.runtime,
                "get_global_func",
                return_value=Mock(return_value=1),
            )
        )

    def make_resolver(self, synthesized, source):
        kernel_plan.record_tuner_lineage(synthesized, source)
        resolver = kernel_plan.KernelPlanResolver(synthesized, ["X", "N"], {}, [0], 1)
        self.addCleanup(resolver._finalizer)
        return resolver

    def make_lib_tuner(self):
        source = LibTunerLike(
            source_kernel,
            source_kernel.arg_names,
            [triton.Config({"BLOCK": 16})],
            ["N"],
            None,
            None,
            do_bench=Mock(),
            use_cuda_graph=True,
        )
        source.strategy = ["log"]
        source.shared_config_pre_hook = Mock()
        source.cache[(32,)] = source.configs[0]
        return source

    def test_equivalent_lib_tuner_reuses_source_and_preserves_configuration(self):
        source = self.make_lib_tuner()
        cache = source.cache
        resolver = self.make_resolver(make_tuner([]), source)
        self.assertIs(resolver.raw_function, source)
        self.assertIsInstance(resolver.raw_function, LibTunerLike)
        self.assertIs(resolver.raw_function.cache, cache)
        self.assertEqual(cache, {(32,): source.configs[0]})
        self.assertIs(resolver.raw_function.do_bench, source.do_bench)
        self.assertIs(resolver.raw_function.strategy, source.strategy)
        self.assertIs(
            resolver.raw_function.shared_config_pre_hook, source.shared_config_pre_hook
        )

    def test_folded_heuristics_keep_synthesized_configs_and_inherit_configuration(self):
        source = self.make_lib_tuner()
        synthesized = triton.autotune(
            configs=[triton.Config({"BLOCK": 16, "FOLDED": 1})], key=[]
        )(source_kernel)
        synthesized.cache[(32,)] = synthesized.configs[0]
        configs = synthesized.configs
        resolver = self.make_resolver(synthesized, source)
        self.assertIs(resolver.raw_function, synthesized)
        self.assertIs(resolver.raw_function.configs, configs)
        self.assertIs(synthesized.do_bench, source.do_bench)
        self.assertIs(synthesized.use_cuda_graph, source.use_cuda_graph)
        self.assertIs(synthesized.shared_config_pre_hook, source.shared_config_pre_hook)
        self.assertEqual(synthesized.keys, source.keys)
        self.assertIs(synthesized.strategy, source.strategy)
        self.assertEqual(synthesized.cache, {})
        self.assertEqual(source.cache, {(32,): source.configs[0]})
        self.assertEqual(resolver._config_keys, ("BLOCK", "FOLDED"))
        self.assertEqual(resolver._config_lookup, {(16, 1): 0})

    def test_equivalent_standard_autotuner_reuses_source_and_preserves_cache(self):
        source = triton.autotune(
            configs=[triton.Config({"BLOCK": 16})], key=["N"], do_bench=Mock()
        )(source_kernel)
        source.cache[(32,)] = source.configs[0]
        cache = source.cache
        resolver = self.make_resolver(make_tuner([]), source)
        self.assertIs(resolver.raw_function, source)
        self.assertIs(resolver.raw_function.do_bench, source.do_bench)
        self.assertIs(resolver.raw_function.cache, cache)
        self.assertEqual(cache, {(32,): source.configs[0]})

    def test_config_equivalence_includes_pre_hooks(self):
        hook = Mock()
        config = triton.Config({"BLOCK": 16}, pre_hook=hook)
        equivalent = triton.Config({"BLOCK": 16}, pre_hook=hook)
        different = triton.Config({"BLOCK": 16}, pre_hook=Mock())
        self.assertTrue(kernel_plan._configs_equivalent([config], [equivalent]))
        self.assertFalse(kernel_plan._configs_equivalent([config], [different]))
        self.assertFalse(kernel_plan._configs_equivalent([config], []))


if __name__ == "__main__":
    unittest.main()
