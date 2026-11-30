import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from pear.trainer.weight_metrics import WeightMetricReader, log_artifact


class MetricTests(unittest.TestCase):
    def test_inventory_deduplicates_ranks_and_report_rejects_empty_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            directory = run / 'weight-space'
            directory.mkdir()
            manifest = {'parameters': [{'region': 'vision', 'global_elements': 100, 'requires_grad': False},
                                       {'region': 'language/layer_00/self_attn', 'global_elements': 10,
                                        'requires_grad': True}]}
            for rank in (0, 1):
                (directory / f'manifest-rank{rank}.json').write_text(json.dumps(manifest))
            metrics = WeightMetricReader(directory).inventory_metrics()
            self.assertEqual(metrics['weight_space/inventory/vision/parameters'], 100)
            self.assertEqual(metrics['weight_space/inventory/language/trainable_parameters'], 10)
            script = Path(__file__).resolve().parents[1] / 'glimmer_rl/15_weight_space.py'
            result = subprocess.run([sys.executable, str(script), str(run), '--require-update'], capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            row = {'grad_norm': 1.0, 'activations': [], 'gradients': [], 'updates': [
                {'region': 'language/layer_00/self_attn', 'sample_changed_count': 1, 'nonfinite_count': 0}]}
            (directory / 'metrics-rank0.jsonl').write_text(json.dumps(row) + '\n')
            result = subprocess.run([sys.executable, str(script), str(run), '--require-update'], capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            row['grad_norm'] = None
            (directory / 'metrics-rank0.jsonl').write_text(json.dumps(row) + '\n')
            result = subprocess.run([sys.executable, str(script), str(run), '--require-update'], capture_output=True)
            self.assertEqual(result.returncode, 1, result.stderr)

    def test_partial_writes_are_retried_and_each_rank_is_consumed_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reader = WeightMetricReader(directory)
            row = {"activations": [{"region": "vision/layer_00", "sample_rms": 2.0}],
                   "gradients": [{"region": "language/layer_03/self_attn", "sample_rms": 3.0}],
                   "updates": [{"region": "language/layer_03/self_attn", "sample_l2": 0.5,
                                "sample_changed_count": 2, "nonfinite_count": 0}]}
            text = json.dumps(row)
            (directory / 'metrics-rank0.jsonl').write_text(text + '\n')
            partial = directory / 'metrics-rank1.jsonl'
            partial.write_text(text[:15])
            first = reader.read_metrics()
            self.assertEqual(first['weight_space/worker_update_records'], 1)
            self.assertEqual(first['weight_space/changed_parameter_samples'], 2)
            self.assertEqual(first['weight_space/vision/activations/sample_rms_mean'], 2.0)
            self.assertEqual(reader.read_metrics(), {})
            with partial.open('a') as stream:
                stream.write(text[15:] + '\n')
            self.assertEqual(reader.read_metrics()['weight_space/worker_update_records'], 1)
            self.assertEqual(reader.read_metrics(), {})

    def test_artifact_uses_existing_run_and_does_not_include_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ('manifest-rank0.json', 'metrics-rank0.jsonl', 'weights.safetensors'):
                (directory / name).write_text('{}')
            added, uploaded = [], []
            artifact = SimpleNamespace(add_file=lambda path, name: added.append(name))
            wandb = SimpleNamespace(run=SimpleNamespace(id='abc', log_artifact=uploaded.append),
                                    Artifact=lambda *args, **kwargs: artifact)
            with patch.dict('sys.modules', {'wandb': wandb}):
                log_artifact(directory)
            self.assertEqual(added, ['manifest-rank0.json', 'metrics-rank0.jsonl'])
            self.assertEqual(uploaded, [artifact])


if __name__ == '__main__':
    unittest.main()
