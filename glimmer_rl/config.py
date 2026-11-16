"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Configuration tree used for RL training
"""

# Imports
from __future__ import annotations
import json
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class TaskConfig:
    benchmark: str = "libero_10"
    task_id: int = 0
    init_state_id: int = 0
    controller: str = "llm_libero"

    # model limits
    max_calls: int = 80
    max_sim_steps: int = 900

    max_step_distance_m: float = 0.1
    sim_steps_per_move: int = 40

    camera_names: tuple[str, ...] = ("agentview", "robot0_eye_in_hand")
    image_size: int = 256
    
    # Absolute-pose controller. Objects of interest and their
    # destinations are read from the task's BDDL goal predicates
    move_tolerance_m: float = 0.005
    settle_steps: int = 5


@dataclass
class RewardConfig:

    use_sparse: bool = True  # +1 on simulator success
    use_subgoal: bool = True  # discrete milestones (placed/held/lifted)
    use_dense: bool = True  # continuous distance shaping

    # costs
    step_cost: float = 0.005
    invalid_cost: float = 0.05
    repeated_invalid_cost: float = 0.10

    # subgoal terms
    # Per BDDL goal condition satisfied. Must exceed holding+lifted, or
    # releasing an object into place would lower the potential.
    placed_weight: float = 0.50
    holding_weight: float = 0.20
    lifted_weight: float = 0.10
    lift_threshold_m: float = 0.03

    # dense terms (location-based, subtracted as distance penalties)
    reach_weight: float = 0.10
    carry_weight: float = 0.10
    distance_scale_m: float = 0.30

    def __post_init__(self) -> None:
        if not (self.use_sparse or self.use_subgoal or self.use_dense):
            raise ValueError("at least one reward ingredient must be enabled")
        if self.use_subgoal and self.placed_weight <= (
            self.holding_weight + self.lifted_weight
        ):
            raise ValueError(
                "placed_weight must exceed holding+lifted, or the policy is "
                "rewarded more for holding an object than for placing it"
            )

    @property
    def name(self) -> str:
        """Readable label for run dirs and metrics, e.g. 'sparse+dense'."""
        parts = [
            n
            for n, on in (
                ("sparse", self.use_sparse),
                ("subgoal", self.use_subgoal),
                ("dense", self.use_dense),
            )
            if on
        ]
        return "+".join(parts)


@dataclass
class PolicyConfig:
    model_path: str = "models/Muse-Glimmer-30B"
    load_in_4bit: bool = True
    # Float32 greatly reduced generation/replay log-prob drift in the
    # task-0 GPU diagnostic. Base weights remain 4-bit when enabled.
    dtype: str = "float32"

    # GPU placement. "auto" shards across every visible CUDA device;
    # restrict which ones with CUDA_VISIBLE_DEVICES rather than here, so
    # the perception services can keep the GPUs they were given.
    device_map: str = "auto"

    max_memory_gb: tuple[float, ...] = ()
    cpu_offload_gb: float = 0.0

    # Trades ~30-40% speed for a large activation-memory saving. Usually
    # what makes a long multimodal prompt fit at all.
    gradient_checkpointing: bool = False

    # e.g. "flash_attention_2" or "sdpa"; None uses the model default.
    attn_implementation: str | None = None

    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    # Sampling parameters for the policy
    temperature: float = 1.0
    top_p: float = 1.0
    # Thinking plus one tool call. At 1024 the model was cut off before
    # the call in 3 of 4 smoke-run replies.
    max_new_tokens: int = 4096
    # Chat-template reasoning level (low / medium / high). None leaves
    # the template default.
    reasoning: str | None = "high"

    image_history: int = 2  # observations whose images stay in prompt


@dataclass
class PPOConfig:
    # Hyperparameters
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_policy: float = 0.2
    clip_value: float = 0.2
    kl_coef: float = 0.05

    # Training parameters
    decisions_per_update: int = 64
    epochs_per_update: int = 2
    minibatch_decisions: int = 8

    # Optimizer parameters
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0
    value_loss_weight: float = 0.5
    value_warmup_updates: int = 10

    # Logging and saving
    total_updates: int = 200
    save_every: int = 10


@dataclass
class RunConfig:
    run_dir: Path = Path("runs/debug")
    seed: int = 0

    task: TaskConfig = field(default_factory=TaskConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def to_dict(self) -> dict[str, Any]:
        def encode(v: Any) -> Any:
            if is_dataclass(v):
                return {f.name: encode(getattr(v, f.name)) for f in fields(v)}
            if isinstance(v, Path):
                return str(v)
            if isinstance(v, tuple):
                return list(v)
            return v

        return encode(self)

    def save(self, path: Path | None = None) -> Path:
        path = path or (self.run_dir / "config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        return path

    @classmethod
    def load(cls, path: Path) -> RunConfig:
        raw = json.loads(Path(path).read_text())
        sub = {
            "task": TaskConfig,
            "reward": RewardConfig,
            "policy": PolicyConfig,
            "ppo": PPOConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, klass in sub.items():
            if key in raw:
                known = {f.name for f in fields(klass)}
                kwargs[key] = klass(**{k: v for k, v in raw[key].items() if k in known})
        if "run_dir" in raw:
            kwargs["run_dir"] = Path(raw["run_dir"])
        if "seed" in raw:
            kwargs["seed"] = raw["seed"]
        return cls(**kwargs)

    def validate(self) -> None:
        p = self.ppo
        if self.task.controller not in ("llm_libero", "simplified"):
            raise ValueError("task.controller must be llm_libero or simplified")
        if p.minibatch_decisions <= 0 or p.decisions_per_update <= 0:
            raise ValueError("decision counts must be positive")
        if p.decisions_per_update % p.minibatch_decisions != 0:
            raise ValueError(
                "decisions_per_update must divide evenly by minibatch_decisions"
            )
        if p.minibatch_decisions > p.decisions_per_update:
            raise ValueError("minibatch larger than update batch")
        if p.gae_lambda < 0.0 or p.gae_lambda > 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
