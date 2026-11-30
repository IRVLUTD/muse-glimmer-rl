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
