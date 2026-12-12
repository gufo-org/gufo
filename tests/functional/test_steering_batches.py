"""CPU checks of the steering_batches helpers (no server or model)."""

import struct
import tempfile
import unittest
from pathlib import Path

import steering_batches


def gguf(path, metadata):
    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    body = b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata))
    for key, value in metadata.items():
        body += string(key)
        if isinstance(value, str):
            body += struct.pack("<I", 8) + string(value)
        else:
            body += struct.pack("<II", 4, value)
    path.write_bytes(body)


class SteeringBatchesTest(unittest.TestCase):
    def test_trunk_excludes_mtp_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.gguf"
            gguf(path, {"general.architecture": "qwen35", "qwen35.block_count": 65,
                        "qwen35.embedding_length": 5120, "qwen35.nextn_predict_layers": 1})
            self.assertEqual(steering_batches.gguf_trunk(path), ("qwen35", 5120, 64))

    def test_control_vector_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v.gguf"
            steering_batches.write_control_vector(path, "qwen35", 8, 3, seed=1)
            data = path.read_bytes()
            self.assertEqual(data[:4], b"GGUF")
            self.assertEqual(struct.unpack("<IQQ", data[4:24]), (3, 3, 3))
            # Three 32-byte-aligned F32 rows of unit norm close the file.
            rows = [struct.unpack("<8f", data[len(data) - 96 + 32 * i:][:32]) for i in range(3)]
            for row in rows:
                self.assertAlmostEqual(sum(x * x for x in row), 1.0, places=5)
            self.assertIn(b"direction.2", data)

    def test_mismatches_compare_tokens_and_logprob_bits(self):
        solo = {("stock", 0): (["a"], [-0.5]), ("ablation", 0): (["b"], [-0.25])}
        rows = [{"tag": "ok", "kind": "stock", "prompt": 0, "tokens": ["a"], "logprobs": [-0.5]},
                {"tag": "leak", "kind": "ablation", "prompt": 0, "tokens": ["b"],
                 "logprobs": [-0.2500001]}]
        self.assertEqual(steering_batches.mismatches(rows, solo), ["leak"])


if __name__ == "__main__":
    unittest.main()
