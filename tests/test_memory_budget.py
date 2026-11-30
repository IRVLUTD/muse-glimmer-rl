import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("budget", Path(__file__).resolve().parents[1] / "glimmer_rl/12_memory_budget.py")
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)


class BudgetTests(unittest.TestCase):
    def test_uses_header_shapes_and_excludes_integer_buffers_and_unindexed_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            header = {"model.vision.weight": {"dtype": "BF16", "shape": [3, 4]},
                      "model.indices": {"dtype": "I64", "shape": [100]},
                      "unused": {"dtype": "F32", "shape": [999]}}
            raw = json.dumps(header).encode()
            (model / "weights.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                "model.vision.weight": "weights.safetensors", "model.indices": "weights.safetensors"}}))
            self.assertEqual(budget.inspect_checkpoint(model), {"model.vision": 12})

    def test_truncated_header_length_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "weights.safetensors").write_bytes(b"short")
            (model / "model.safetensors.index.json").write_text('{"weight_map":{"x":"weights.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "truncated"):
                budget.inspect_checkpoint(model)
