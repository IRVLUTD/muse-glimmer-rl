import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("muse_launch", ROOT / "glimmer_rl/09_train.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


class LaunchTests(unittest.TestCase):
    def args(self, **updates):
        values = dict(model=Path("/models/Muse"), run_dir=Path("/runs/muse"), work_dir=Path("/work"),
                      group_size=4, batch_groups=2, trainer_gpus=2, rollout_gpus=2, tp=2,
                      trainer_nodes=1, rollout_nodes=1, prompt_tokens=4096, response_tokens=8192,
                      updates=1, dtype="bfloat16", wandb=False, stream_optimizer=False, overrides=[])
        return SimpleNamespace(**(values | updates))

    def test_launch_selects_muse_and_local_parser_without_qwen_overrides(self):
        command = launch.build_command(self.args())
        self.assertIn("+muse_glimmer=config", command)
        self.assertIn("actor_rollout_ref.rollout.tensor_model_parallel_size=2", command)
        self.assertTrue(any("pear.models.muse_glimmer.tool_parser" in arg for arg in command))
        self.assertNotIn("+qwen3_5=config", command)
        self.assertFalse(any("third_party" in arg for arg in command))

    def test_invalid_group_and_tp_are_rejected(self):
        for updates in ({"group_size": 1}, {"tp": 0}, {"tp": 3}, {"updates": 0}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                launch.build_command(self.args(**updates))

    def test_generic_streamed_optimizer_is_explicitly_opt_in(self):
        base = launch.build_command(self.args())
        self.assertFalse(any("stream_optimizer_states=true" in arg for arg in base))
        stream = launch.build_command(self.args(stream_optimizer=True))
        self.assertIn("actor_rollout_ref.actor.fsdp_config.stream_optimizer_states=true", stream)
        self.assertIn("actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=true", stream)

    def test_qwen_pilot_uses_qwen_parser_and_original_stage_one_tasks(self):
        command = launch.build_command(self.args(family="qwen-lora"))
        self.assertIn("+qwen_lora_ada=config", command)
        self.assertTrue(any("pear.models.qwen3_5.tool_parser" in arg for arg in command))
        self.assertTrue(any("libero_gso_all.json" in arg for arg in command))
        self.assertTrue(any("libero_goal_val.json" in arg for arg in command))
        self.assertFalse(any("muse_glimmer" in arg for arg in command))
        with self.assertRaisesRegex(ValueError, "ordinary AdamW"):
            launch.build_command(self.args(family="qwen-lora", stream_optimizer=True))

    def test_eight_trajectory_group_fits_the_async_session_cap(self):
        command = launch.build_command(self.args(family="qwen-lora", group_size=8, batch_groups=1))
        self.assertIn("run_sizes.sessions_per_replica=8", command)
        self.assertIn("run_sizes.seqs_per_session=1", command)
        # Two replicas can split the group, without increasing per-engine slots.
        command = launch.build_command(self.args(family="qwen-lora", group_size=8, rollout_gpus=4))
        self.assertIn("run_sizes.sessions_per_replica=4", command)

    def test_qwen_entrypoint_preserves_upstream_episode_budget_with_four_trajectories(self):
        # Exercise the actual wrapper and argument parser, not duplicated defaults.
        result = subprocess.run([sys.executable, str(ROOT / 'glimmer_rl/13_qwen_lora.py'),
                                 '--model', '/models/Qwen', '--work-dir', '/work', '--run-dir', '/runs/qwen',
                                 '--trainer-gpus', '2', '--rollout-gpus', '2'],
                                capture_output=True, text=True, check=True)
        import shlex
        command = shlex.split(result.stdout)
        upstream = (ROOT / 'third_party/pear-fork/examples/models/qwen3_8_27b_pear/train/run_stage1.sh')
        if upstream.is_file():
            self.assertIn('MAX_RESPONSE=${MAX_RESPONSE:-160000}', upstream.read_text())
        for setting in ('data.max_response_length=160000', 'actor_rollout_ref.rollout.n=4',
                        'actor_rollout_ref.rollout.max_model_len=164096',
                        'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=82048',
                        'actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=2',
                        'run_sizes.sessions_per_replica=4', '+actor_rollout_ref.rollout.limit_images=641',
                        '+data.apply_chat_template_kwargs.enable_thinking=true'):
            self.assertIn(setting, command)

    def test_sequence_parallel_size_must_fit_the_training_pool(self):
        for size in (0, 3, 4):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'sequence parallel'):
                launch.build_command(self.args(sequence_parallel=size))

    def test_numbered_sources_are_the_runtime_sources(self):
        pairs = {"pear/trainer/main.py": "06_trainer_main.py", "pear/trainer/runner.py": "07_training_runner.py",
                 "pear/trainer/engine.py": "08_training_engine.py", "pear/agent_loop/agent_loop.py": "03_agent_loop.py",
                 "pear/envs/tool.py": "04_environment_tool.py", "pear/configs/training.yaml": "05_training.yaml"}
        for runtime, numbered in pairs.items():
            self.assertEqual((ROOT / runtime).resolve(), ROOT / "glimmer_rl" / numbered)

    def test_coreweave_and_weight_metrics_are_forwarded_without_credentials(self):
        command = launch.build_command(self.args(family="qwen-lora", wandb=True, log_weight_space=True,
                                                 wandb_entity="research-team"))
        self.assertIn("actor_rollout_ref.actor.fsdp_config.weight_space_logging=true", command)
        self.assertTrue(any("WANDB_BASE_URL" in item and "api.forge.coreweave.com" in item for item in command))
        self.assertTrue(any('WANDB_ENTITY="research-team"' in item for item in command))
        self.assertTrue(any('trainer.rollout_data_dir=' in item for item in command))
        self.assertFalse(any("API_KEY" in item for item in command))
        with self.assertRaisesRegex(ValueError, "single-node"):
            launch.build_command(self.args(log_weight_space=True, trainer_nodes=2))

    def test_original_prompt_has_task_and_environment_slots(self):
        text = (ROOT / "pear/envs/system_prompt.md").read_text()
        self.assertIn("{instruction}", text)
        self.assertIn("{environment}", text)


if __name__ == "__main__":
    unittest.main()
