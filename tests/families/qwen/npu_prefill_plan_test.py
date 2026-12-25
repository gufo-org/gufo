#!/usr/bin/env python3
"""Check the rolled schedules of the prefill and of the audio encoder against
the layouts that their hosts read."""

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


if __name__ == '__main__':
    unittest.main()
