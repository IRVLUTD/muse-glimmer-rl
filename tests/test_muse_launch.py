import importlib.util
from pathlib import Path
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

    def test_numbered_sources_are_the_runtime_sources(self):
        pairs = {"pear/trainer/main.py": "06_trainer_main.py", "pear/trainer/runner.py": "07_training_runner.py",
                 "pear/trainer/engine.py": "08_training_engine.py", "pear/agent_loop/agent_loop.py": "03_agent_loop.py",
                 "pear/envs/tool.py": "04_environment_tool.py", "pear/configs/training.yaml": "05_training.yaml"}
        for runtime, numbered in pairs.items():
            self.assertEqual((ROOT / runtime).resolve(), ROOT / "glimmer_rl" / numbered)

    def test_original_prompt_has_task_and_environment_slots(self):
        text = (ROOT / "pear/envs/system_prompt.md").read_text()
        self.assertIn("{instruction}", text)
        self.assertIn("{environment}", text)


if __name__ == "__main__":
    unittest.main()
