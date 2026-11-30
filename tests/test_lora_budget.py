import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("lora_budget", Path(__file__).resolve().parents[1] / "glimmer_rl/14_lora_budget.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class LoRABudgetTests(unittest.TestCase):
    def test_exact_targets_and_rank_parameter_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            names = ["model.language_model.layers.0.self_attn.q_proj.weight",
                     "model.visual.blocks.0.q_proj.weight"]
            header = {name: {"dtype": "BF16", "shape": [8, 4]} for name in names}
            raw = json.dumps(header).encode()
            (model / "weights.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: "weights.safetensors" for name in names}}))
            pattern = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
            rows = audit.adapter_inventory(model, pattern, 16)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["adapter_parameters"], 16 * (8 + 4))
            with self.assertRaisesRegex(ValueError, "no checkpoint"):
                audit.adapter_inventory(model, "not_a_module", 16)
