#!/usr/bin/env python3
"""Check the rolled schedules of the prefill, of the audio encoder and of
EmbeddingGemma 2's against the layouts that their hosts read."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path / 'plan.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PREFILL = load('prefill_plan', 'src/families/qwen/npu/kernels/qwen3pre')
ENCODER = load('encoder_plan', 'src/models/qwen3_asr/npu/kernels/qwen3aud')
EMBEDDING = load('embedding_plan', 'src/models/embedding_gemma2/npu/kernels/gemma2enc')


def transfers(phases):
    """All of the phases but their names, which only the hosts read."""
    return [{key: value for key, value in phase.items() if key != 'what'} for phase in phases]


class PlanTest(unittest.TestCase):
    def check_weights(self, plan):
        """The products' weights follow each other in the order they run."""
        at = 0
        for phase in plan.phases:
            if phase['kind'] == 'gemm':
                self.assertEqual(phase['b'], at)
                at += (phase['K'] + phase.get('bias', 0) * 64) * phase['N'] // 8
        self.assertEqual(at, plan.b_size)

    def test_prefill(self):
        layouts = []
        for rows in PREFILL.VARIANTS:
            plan = PREFILL.Plan(rows)
            with self.subTest(rows=rows):
                rolled = [phase for run in plan.schedule(range) for phase in run]
                self.assertEqual(transfers(rolled), transfers(plan.phases))
                self.assertEqual(len(plan.codes()), len(plan.phases))
                self.check_weights(plan)
            # The host writes one buffer of weights for all variants.
            layouts.append((plan.norms, plan.qs, plan.b_size,
                            [p['b'] for p in plan.phases if p['kind'] == 'gemm']))
        self.assertTrue(all(layout == layouts[0] for layout in layouts))

    def test_encoder(self):
        layouts = []
        for rows in ENCODER.VARIANTS:
            plan = ENCODER.Plan(rows)
            with self.subTest(rows=rows):
                rolled = [plan.phases[0]]
                for layer in range(ENCODER.LAYERS):
                    rolled.extend(plan.layer_phases(layer))
                self.assertEqual(transfers(rolled + plan.tail), transfers(plan.phases))
                # The plan's object has 16 words, two of them the rows.
                self.assertLessEqual(len(plan.codes()), 14)
                self.check_weights(plan)
            layouts.append((plan.plan, plan.first_norm, plan.vectors, plan.b_size, plan.out))
        self.assertTrue(all(layout == layouts[0] for layout in layouts))

    def test_embedding(self):
        layouts, places = [], {}
        for rows in EMBEDDING.VARIANTS:
            plan = EMBEDDING.Plan(rows)
            with self.subTest(rows=rows):
                rolled = [phase for run in plan.schedule(range) for phase in run]
                self.assertEqual(rolled, plan.phases[1:])
                self.assertEqual(len(plan.codes()), 2 + 1 + 12 + 19)
                # Two dispatches run the same phases as one.
                first, rest = ([phase for run in plan.schedule(range, part) for phase in run]
                               for part in (EMBEDDING.FIRST_PART, EMBEDDING.REST))
                self.assertEqual(first + rest, plan.phases[1:])
                self.assertEqual(plan.part_phases, (len(plan.phases), 1 + len(first), len(rest)))
                # Each sweep of the context has every key of its queries' windows.
                queries = plan.tile * EMBEDDING.COLS
                for sweep, start in enumerate(plan.starts):
                    first = sweep * queries
                    self.assertLessEqual(start, max(0, first - EMBEDDING.WINDOW))
                    self.assertGreaterEqual(start + plan.band,
                                            min(rows, first + queries + EMBEDDING.WINDOW))
            # The host writes the weights once for all variants, and what goes
            # with the rows again when their places differ.
            layouts.append((plan.plan, plan.first_norm, plan.vectors, plan.b_size))
            layout = min(r for r in EMBEDDING.LAYOUTS if plan.room <= r)
            places.setdefault(layout, []).append((plan.own, plan.qs))
        self.assertTrue(all(layout == layouts[0] for layout in layouts))
        self.assertTrue(all(place == same[0] for same in places.values() for place in same))


if __name__ == '__main__':
    unittest.main()
