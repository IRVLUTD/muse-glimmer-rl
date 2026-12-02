"""Check the actual two-host entrypoints without starting Ray or loading weights."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/run_qwen_two_hosts.sh'


class TwoHostTests(unittest.TestCase):
    def dry_run(self, mode):
        env = {**os.environ, 'CLUSTER_DRY_RUN': '1', 'TRAINER_GPU_IDS': '0,1,2,3', 'ROLLOUT_GPU_IDS': '1,2'}
        return subprocess.run(['bash', str(SCRIPT), mode], env=env, capture_output=True, text=True, check=True).stdout

    def test_head_and_rollout_offer_separate_gpu_sets(self):
        head, rollout = self.dry_run('head'), self.dry_run('rollout')
        self.assertIn('CUDA_VISIBLE_DEVICES=0,1,2,3', head)
        self.assertIn('start_ray_node.sh trainer', head)
        self.assertIn('CUDA_VISIBLE_DEVICES=1,2', rollout)
        self.assertIn('start_ray_node.sh rollout 10.176.140.100:6379', rollout)

    def test_train_pins_driver_and_retains_rollout_memory_headroom(self):
        output = self.dry_run('train')
        self.assertIn('trainer_gpus=4 rollout_gpus=2 sp=4 driver=pear_driver', output)
        self.assertIn('standalone_gpu_memory_utilization=0.75', output)
        self.assertIn('required_node_resource=trainer', output)
        self.assertIn('algorithm.filter_groups.max_num_gen_batches=0', output)

    def test_four_trajectories_keep_full_episode_budget_and_admission(self):
        import shlex
        result = subprocess.run([sys.executable, str(ROOT / 'glimmer_rl/13_qwen_lora.py'),
                                 '--model', '/models/Qwen', '--work-dir', '/work', '--run-dir', '/runs/g4',
                                 '--trainer-gpus', '4', '--rollout-gpus', '2',
                                 '--sequence-parallel', '4', '--group-size', '4'],
                                check=True, capture_output=True, text=True)
        command = shlex.split(result.stdout)
        for value in ('data.max_response_length=160000', 'actor_rollout_ref.rollout.n=4',
                      'run_sizes.sessions_per_replica=4', 'data.train_batch_size=1',
                      'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=41024'):
            self.assertIn(value, command)

    def test_two_shell_layers_forward_the_real_training_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            binary = directory / 'bin'
            python = directory / 'work/envs/verl/bin/python'
            run = directory / 'run'
            binary.mkdir()
            python.parent.mkdir(parents=True)
            run.mkdir()
            for marker in ('.config-checked', '.gpu-checked'):
                (run / marker).touch()
            hostname = binary / 'hostname'
            hostname.write_text('#!/bin/sh\nprintf "cs94085\\n"\n')
            hostname.chmod(0o755)
            python.write_text('#!/usr/bin/env python3\nimport json, os, sys\n'
                              'with open(os.environ["CAPTURE"], "a") as f: '
                              'f.write(json.dumps({"argv": sys.argv[1:], "driver": '
                              'os.environ.get("PEAR_DRIVER_RESOURCE")}) + "\\n")\n')
            python.chmod(0o755)
            env = {**os.environ, 'PATH': str(binary) + os.pathsep + os.environ['PATH'],
                   'WORK_DIR': str(directory / 'work'), 'PILOT_RUN': str(run),
                   'TMPDIR': str(directory / 'tmp'), 'HF_HUB_CACHE': str(directory / 'hf'),
                   'UV_CACHE_DIR': str(directory / 'uv'), 'CAPTURE': str(directory / 'calls.jsonl'),
                   'CLUSTER_DRY_RUN': '0', 'TRAINER_GPU_IDS': '0,1,2,3', 'ROLLOUT_GPU_IDS': '1,2'}
            subprocess.run(['bash', str(SCRIPT), 'train'], env=env, check=True, capture_output=True, text=True)
            calls = [json.loads(line) for line in (directory / 'calls.jsonl').read_text().splitlines()]
            args = calls[0]['argv']
            self.assertEqual(args[args.index('--trainer-gpus') + 1], '4')
            self.assertEqual(args[args.index('--rollout-gpus') + 1], '2')
            self.assertEqual(args[args.index('--sequence-parallel') + 1], '4')
            self.assertEqual(args[args.index('--group-size') + 1], '4')
            self.assertIn('--execute', args)
            self.assertEqual(calls[0]['driver'], 'pear_driver')
            self.assertEqual(calls[1]['argv'][-1], '--require-update')

    def test_driver_resource_is_optional_and_does_not_consume_trainer_slots(self):
        path = ROOT / 'glimmer_rl/07_training_runner.py'
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'TrainingRunner')
        for environment, expected in (({}, {}), ({'PEAR_DRIVER_RESOURCE': 'pear_driver'}, {'pear_driver': 0.001})):
            def remote(**options):
                def decorate(actor):
                    actor.options_used = options
                    return actor
                return decorate
            namespace = {'os': SimpleNamespace(environ=environment), 'ray': SimpleNamespace(remote=remote),
                         'PearTaskRunner': object, 'DictConfig': object, 'PPOTrainer': object}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), 'exec'), namespace)
            self.assertEqual(namespace['TrainingRunner'].options_used['resources'], expected)


if __name__ == '__main__':
    unittest.main()
