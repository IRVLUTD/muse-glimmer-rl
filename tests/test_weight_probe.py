"""CPU tests of observational hooks and real optimizer changes (no model download)."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from pear.trainer.weight_probe import WeightSpaceProbe, bounded_sample, region, source_weight


class ProbeTests(unittest.TestCase):
    def model(self):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.visual = torch.nn.Module()
        model.model.visual.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        model.model.language_model = torch.nn.Module()
        model.model.language_model.layers = torch.nn.ModuleList([torch.nn.Linear(4, 1)])
        for param in model.model.visual.parameters():
            param.requires_grad_(False)
        return model

    def test_hooks_preserve_outputs_and_log_frozen_vision_and_real_updates(self):
        torch.manual_seed(8)
        actual, reference = self.model(), self.model()
        reference.load_state_dict(actual.state_dict())
        x = torch.randn(3, 4)
        with tempfile.TemporaryDirectory() as tmp:
            probe = WeightSpaceProbe(actual, tmp, sample_elements=8)
            optimizer = torch.optim.AdamW(actual.parameters(), lr=0.01)
            baseline = torch.optim.AdamW(reference.parameters(), lr=0.01)
            for model, opt in ((actual, optimizer), (reference, baseline)):
                probe.active = model is actual
                result = model.model.language_model.layers[0](model.model.visual.blocks[0](x))
                result.square().mean().backward()
                if model is actual:
                    probe.before_step()
                opt.step()
                if model is actual:
                    probe.after_step(1.0)
            for param, expected in zip(actual.parameters(), reference.parameters()):
                torch.testing.assert_close(param, expected, rtol=0, atol=0)
            row = json.loads(probe.path.read_text())
            self.assertTrue(any(item['region'].startswith('vision') for item in row['activations']))
            self.assertFalse(any(item['region'].startswith('vision') for item in row['updates']))
            self.assertGreater(sum(item['sample_changed_count'] for item in row['updates']), 0)
            self.assertTrue(all(item['sample_count'] <= 8 for item in row['updates']))
            manifest = json.loads(next(Path(tmp).glob('manifest-*.json')).read_text())
            self.assertTrue(any(not item['requires_grad'] and item['region'].startswith('vision')
                                for item in manifest['parameters']))
            probe.close()

    def test_noncontiguous_samples_and_component_mapping(self):
        x = torch.arange(24.).reshape(4, 6).T
        torch.testing.assert_close(bounded_sample(x, 5), x.reshape(-1)[torch.linspace(0, 23, 5).long()])
        self.assertEqual(region('base_model.model.model.visual.merger.weight'), 'vision_connector')
        self.assertEqual(region('base_model.model.model.language_model.layers.11.linear_attn.in_proj.weight'),
                         'language/layer_11/linear_attn')
        self.assertEqual(source_weight('base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.default.weight'),
                         'model.language_model.layers.3.self_attn.q_proj.weight')


if __name__ == '__main__':
    unittest.main()
