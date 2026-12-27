#!/usr/bin/env python3
"""Check the decoder's buffer layout, which its transfers and the host share."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    'decoder_layout', ROOT / 'src/families/qwen/npu/kernels/qwen3dec/layout.py')
LAYOUT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAYOUT)


class DecoderPlanTest(unittest.TestCase):
    def test_regions_follow_each_other_on_pages(self):
        layout = LAYOUT.Layout()
        columns_sets = LAYOUT.COLS * LAYOUT.SETS
        # Bytes that each region holds, in order.
        sizes = {
            'input': columns_sets * LAYOUT.OBJECT,
            'rope': LAYOUT.OBJECT,
            'x_attn': columns_sets * LAYOUT.UNIT,
            'x_out': columns_sets * LAYOUT.UNIT,
            'x_ffn': columns_sets * LAYOUT.UNIT,
            'act': 3 * columns_sets * LAYOUT.UNIT,
            'closing': LAYOUT.COLS * layout.closing_stride,
            'qkv': LAYOUT.LAYERS * layout.qkv_stride,
            'kv': 0,
        }
        items = layout.items()
        offsets = [items[name] for name in sizes]
        self.assertEqual(offsets[0], 0)
        for (name, size), at, end in zip(sizes.items(), offsets, offsets[1:]):
            with self.subTest(region=name):
                self.assertEqual(at % 4096, 0)
                self.assertGreaterEqual(end - at, size)
        # The pass's parameters close the first input object, after the rows of
        # its cores, and before its end.
        self.assertGreaterEqual(items['params'], LAYOUT.ROWS * 2048)
        self.assertLess(items['params'], LAYOUT.OBJECT)

    def test_an_object_holds_whole_cache_entries(self):
        self.assertEqual(LAYOUT.ENTRIES * LAYOUT.ENTRY, LAYOUT.OBJECT)


if __name__ == '__main__':
    unittest.main()
