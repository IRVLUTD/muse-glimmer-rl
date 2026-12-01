"""Exercise the real config and server methods without importing a GPU stack."""
import ast
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_class(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == name)
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node],
                        type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace[name]


class LMCacheTests(unittest.TestCase):
    def test_local_rollout_budget_exceeds_tp2_weight_storage(self):
        import yaml
        profile = yaml.safe_load((ROOT / 'pear/models/qwen_lora_ada/config.yaml').read_text())
        rollout = profile['actor_rollout_ref']['rollout']
        self.assertTrue(profile['actor_rollout_ref']['model']['lora']['merge'])
        engine = profile['actor_rollout_ref']['actor']['fsdp_config']
        self.assertTrue(engine['stream_lora_export'])
        self.assertFalse(engine['param_offload'])
        self.assertFalse(engine['offload_policy'])
        # Reported checkpoint budget: 51.75 GiB BF16, TP2 on 48 GiB devices.
        for key in ('gpu_memory_utilization', 'standalone_gpu_memory_utilization'):
            self.assertGreater(48 * rollout[key], 51.75 / 2)
            self.assertLess(rollout[key], 1)

    def test_runtime_sizes_reject_a_group_that_cannot_be_dispatched(self):
        run_config = load_class(ROOT / 'pear/trainer/config.py', 'RunConfig', {})
        cfg = SimpleNamespace(
            run_sizes=SimpleNamespace(sessions_per_replica=4, seqs_per_session=1, seqs_per_agent_worker=8),
            actor_rollout_ref=SimpleNamespace(rollout=SimpleNamespace(
                nnodes=1, n_gpus_per_node=2, tensor_model_parallel_size=2, n=8,
                agent=SimpleNamespace(num_workers=0))),
            trainer=SimpleNamespace(v1=SimpleNamespace(sampler=SimpleNamespace(max_inflight_sessions=None))))
        with self.assertRaisesRegex(ValueError, 'whole GRPO group'):
            run_config(cfg)._set_sizes()
        cfg.run_sizes.sessions_per_replica = 8
        run_config(cfg)._set_sizes()
        self.assertEqual(cfg.trainer.v1.sampler.max_inflight_sessions, 8)
        self.assertEqual(cfg.actor_rollout_ref.rollout.max_num_seqs, 8)
        self.assertEqual(cfg.actor_rollout_ref.rollout.agent.num_workers, 1)

        # All four trajectories may be admitted while vLLM decodes one at a
        # time. Admission must not be reduced to one (that deadlocks a group).
        cfg.actor_rollout_ref.rollout.n = 4
        cfg.run_sizes.sessions_per_replica = 4
        cfg.run_sizes.max_num_seqs_per_replica = 1
        run_config(cfg)._set_sizes()
        self.assertEqual(cfg.trainer.v1.sampler.max_inflight_sessions, 4)
        self.assertEqual(cfg.actor_rollout_ref.rollout.max_num_seqs, 1)
        for cap in (0, -1, True, 1.5):
            cfg.run_sizes.max_num_seqs_per_replica = cap
            with self.subTest(cap=cap), self.assertRaisesRegex(ValueError, 'positive integer'):
                run_config(cfg)._set_sizes()
        cfg.actor_rollout_ref.rollout.n = 2
        cfg.run_sizes.max_num_seqs_per_replica = None
        cfg.run_sizes.sessions_per_replica = 4
        run_config(cfg)._set_sizes()
        self.assertEqual(cfg.actor_rollout_ref.rollout.agent.num_workers, 1)

    def config_class(self):
        @dataclass
        class Base:
            custom: dict = field(default_factory=dict)
            kernels: str | None = None
            name: str = 'vllm'
            free_cache_engine: bool = False
            checkpoint_engine: object = field(default_factory=lambda: SimpleNamespace(backend='naive'))

            def __post_init__(self):
                pass

        return load_class(ROOT / 'pear/rollout/config.py', 'PearRolloutConfig',
                          {'dataclass': dataclass, 'field': field, 'RolloutConfig': Base})

    def test_missing_block_is_rejected_before_worker_initialization(self):
        config = self.config_class()
        for custom in ({}, {'lmcache': {}}, {'lmcache': {'enable': 'false'}}):
            with self.subTest(custom=custom), self.assertRaisesRegex(ValueError, 'explicitly set enable'):
                config(custom=custom)
        with self.assertRaisesRegex(ValueError, 'positive l1_size_gb'):
            config(custom={'lmcache': {'enable': True}})

    def test_shipped_base_config_runs_real_server_with_sidecar_disabled(self):
        import yaml
        base = yaml.safe_load((ROOT / 'pear/configs/base.yaml').read_text())
        cfg = self.config_class()(custom=base['actor_rollout_ref']['rollout']['custom'])

        class Parent:
            def _preprocess_engine_kwargs(self, kwargs):
                kwargs['parent_called'] = True

        def unexpected_sidecar(*args, **kwargs):
            raise AssertionError('the local pilot must not allocate a CPU LMCache tier')

        server_class = load_class(ROOT / 'pear/rollout/lmcache.py', 'LMCacheVLLMServer',
                                  {'vLLMHttpServer': Parent, 'LMCacheSidecar': unexpected_sidecar})
        server = server_class()
        server.config = cfg
        kwargs = {}
        server._preprocess_engine_kwargs(kwargs)
        self.assertEqual(kwargs, {'parent_called': True})
        self.assertIsNone(server.lmcache_sidecar)


if __name__ == '__main__':
    unittest.main()
