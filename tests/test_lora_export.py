"""Real tensor and two-rank DTensor tests; no large checkpoint or GPU needed."""
import copy
import ast
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp

from pear.trainer.lora_export import materialize, stream_merged_lora_weights


class LinearLoRA(nn.Module):
    """Ordinary Linear adapter protocol, for CPU tests without a PEFT install."""
    def __init__(self):
        super().__init__()
        self.base_layer = nn.Linear(3, 4, bias=False)
        self.base_layer.requires_grad_(False)
        self.lora_A = nn.ModuleDict({'default': nn.Linear(3, 2, bias=False)})
        self.lora_B = nn.ModuleDict({'default': nn.Linear(2, 4, bias=False)})
        self.scaling = {'default': 2.0}
        self.active_adapters = ['default']
        self.use_dora = {'default': False}
        self.merged = self.disable_adapters = self.fan_in_fan_out = False

    def forward(self, x):
        return self.base_layer(x) + self.lora_B['default'](self.lora_A['default'](x)) * 2


class TinyPolicy(nn.Module):
    def __init__(self, with_adapter=True):
        super().__init__()
        self.linear = LinearLoRA() if with_adapter else nn.Linear(3, 4, bias=False)
        self.head = nn.Linear(4, 2, bias=False)
        self.head.requires_grad_(False)

    def forward(self, x):
        return self.head(self.linear(x))


def sharded_export_worker(rank, world_size, init_file):
    dist.init_process_group('gloo', init_method=f'file://{init_file}', rank=rank, world_size=world_size)
    try:
        try:
            from torch.distributed.tensor import distribute_tensor, Shard
        except ImportError:
            from torch.distributed._tensor import distribute_tensor, Shard
        from torch.distributed.device_mesh import init_device_mesh
        torch.manual_seed(11)
        model = TinyPolicy()
        reference = copy.deepcopy(model)
        mesh = init_device_mesh('cpu', (world_size,))
        for name, param in list(model.named_parameters()):
            owner, leaf = name.rsplit('.', 1)
            shard = distribute_tensor(param.detach(), mesh, [Shard(0)])
            setattr(model.get_submodule(owner), leaf, nn.Parameter(shard, requires_grad=param.requires_grad))
        exported = dict(stream_merged_lora_weights(model, 'cpu'))
        dense = TinyPolicy(with_adapter=False)
        dense.load_state_dict(exported)
        x = torch.randn(5, 3)
        torch.testing.assert_close(dense(x), reference(x), rtol=1e-5, atol=1e-6)
        for (name, param), (_, original) in zip(model.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(param.full_tensor(), original, rtol=0, atol=0)
        assert all('lora_' not in name and 'base_layer' not in name for name in exported)
    finally:
        dist.destroy_process_group()


class LoRAExportTests(unittest.TestCase):
    def test_export_matches_forward_and_never_modifies_training_parameters(self):
        torch.manual_seed(11)
        model = TinyPolicy()
        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        x = torch.randn(5, 3)
        dense = TinyPolicy(with_adapter=False)
        dense.load_state_dict(dict(stream_merged_lora_weights(model, 'cpu')))
        torch.testing.assert_close(dense(x), model(x), rtol=1e-5, atol=1e-6)
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)
        # Cancellation halfway through needs no restore or unmerge operation.
        gen = stream_merged_lora_weights(model, 'cpu')
        next(gen)
        gen.close()
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)

    def test_export_is_lazy_and_rejects_unsupported_dora(self):
        model = TinyPolicy()
        with patch('pear.trainer.lora_export.materialize', wraps=materialize) as gather:
            gen = stream_merged_lora_weights(model, 'cpu')
            self.assertEqual(gather.call_count, 0)
            name, _ = next(gen)
            self.assertEqual(name, 'linear.weight')
            # Only this weight and its two adapter factors were materialized.
            self.assertEqual(gather.call_count, 3)
            gen.close()
        model.linear.use_dora['default'] = True
        with self.assertRaisesRegex(ValueError, 'DoRA'):
            next(stream_merged_lora_weights(model, 'cpu'))

    def test_async_engine_bypasses_full_model_collector_and_converts_names(self):
        path = Path(__file__).resolve().parents[1] / 'glimmer_rl/08_training_engine.py'
        cls = next(node for node in ast.parse(path.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == 'PearFSDPEngine')
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'get_per_tensor_param')
        fake = ast.ClassDef(name='Engine', bases=[ast.Name(id='Parent', ctx=ast.Load())], keywords=[],
                            body=[method], decorator_list=[])
        tree = ast.fix_missing_locations(ast.Module(body=[fake], type_ignores=[]))

        class Parent:
            def get_per_tensor_param(self, **kwargs):
                raise AssertionError('must not use the full-model CPU collector')

        namespace = {'Parent': Parent}
        exec(compile(tree, str(path), 'exec'), namespace)
        engine = namespace['Engine']()
        engine.module = TinyPolicy()
        engine.rank = 0
        engine.engine_config = SimpleNamespace(stream_lora_export=True)
        engine.model_config = SimpleNamespace(lora_rank=2, lora={'merge': True},
                                              hf_config=SimpleNamespace(model_type='qwen3_5'))
        mapping = ModuleType('verl.utils.model')
        mapping.convert_weight_keys = lambda state, model: {f'hf.{key}': value for key, value in state.items()}
        with patch.dict('sys.modules', {'verl.utils.model': mapping}):
            params, peft_config = engine.get_per_tensor_param()
            self.assertIsNone(peft_config)
            self.assertEqual(set(dict(params)), {'hf.linear.weight', 'hf.head.weight'})

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), 'requires Gloo')
    def test_two_rank_shards_export_the_same_dense_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(sharded_export_worker, args=(2, str(Path(tmp) / 'rendezvous')), nprocs=2, join=True)

    @unittest.skipUnless(importlib.util.find_spec('peft'), 'PEFT parity runs in the server training environment')
    def test_real_peft_merge_parity(self):
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(11)
        model = get_peft_model(TinyPolicy(with_adapter=False), LoraConfig(
            r=2, lora_alpha=4, target_modules=['linear'], init_lora_weights=False))
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                current = copy.deepcopy(model).to(dtype)
                reference = copy.deepcopy(current).merge_and_unload(safe_merge=True)
                before = {name: param.detach().clone() for name, param in current.named_parameters()}
                actual = dict(stream_merged_lora_weights(current, 'cpu'))
                for name, weight in reference.state_dict().items():
                    torch.testing.assert_close(actual[name], weight, rtol=0, atol=0)
                for name, param in current.named_parameters():
                    torch.testing.assert_close(param, before[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
