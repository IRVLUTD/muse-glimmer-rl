from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf

from pear.trainer.engine import PearFSDPEngine
from verl.workers.config import FSDPEngineConfig


@dataclass
class PearFSDPEngineConfig(FSDPEngineConfig):
    """verl's FSDP engine config with the keys of PEAR's engine: a model family's training kernels and whether they
    install a GPU generation's backend."""

    # a model family's training kernels, by class path (pear/models/kernels.py); None: verl's engine as it is
    kernels: str | None = None
    # whether the kernels install the backend of the machine's GPU generation, beside what they install on any GPU
    use_gpu_backend: bool = False
    # The original chunked AdamW update without a model-family kernel backend.
    stream_optimizer_states: bool = False
    weight_space_logging: bool = False
    weight_space_sample_elements: int = 2048
    stream_lora_export: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()

        if self.weight_space_sample_elements < 1:
            raise ValueError("weight_space_sample_elements must be positive")
        if self.stream_lora_export and (self.strategy != "fsdp2" or self.param_offload or self.offload_policy):
            raise ValueError("stream_lora_export requires FSDP2 with GPU-resident parameter shards")

        if self.stream_optimizer_states and not self.optimizer_offload_step:
            raise ValueError("stream_optimizer_states requires optimizer_offload_step=true")

        if self.use_gpu_backend and not self.kernels:
            raise ValueError(
                "actor.fsdp_config.use_gpu_backend requires actor.fsdp_config.kernels, whose GPU backend it is."
            )
        # verl only keeps FSDP2 from casting the layers' inputs back: the fp32 stream itself is a model family's
        if (self.mixed_precision or {}).get("fp32_residual") and not self.kernels:
            raise ValueError(
                "actor.fsdp_config.mixed_precision.fp32_residual requires actor.fsdp_config.kernels, "
                "whose stream it is."
            )
        # importing this class registered PEAR's engine; another device or vendor key may still win the lookup
        if self.kernels or self.stream_optimizer_states or self.weight_space_logging or self.stream_lora_export:
            PearFSDPEngine.require_registered(self.strategy)


class RunConfig:
    """A run's composed config as an entry point hands it to verl's launch."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def prepare(self) -> None:
        """Sets what follows from the run's sizes and resolves the workers' environment."""
        from pear.rollout.config import PearRolloutConfig
        # Catch a missing recipe block before Ray starts loading either model pool.
        PearRolloutConfig.validate_lmcache_config(self.config.actor_rollout_ref.rollout.custom)
        actor = self.config.actor_rollout_ref
        if actor.actor.fsdp_config.get("stream_lora_export", False):
            if actor.model.lora_rank <= 0 or not actor.model.lora.get("merge", False):
                raise ValueError("stream_lora_export requires LoRA and model.lora.merge=true")
        self._set_sizes()

        # verl merges the workers' environment into its own outside this config, where a value that interpolates one of
        # the run's keys would stay its text
        OmegaConf.resolve(self.config.ray_kwargs)

    def _set_sizes(self) -> None:
        """Sets verl's keys that follow from run_sizes: a replica's decoding slots, the agent loop's processes and the
        sessions kept generating across all replicas."""
        sizes = self.config.run_sizes
        if sizes.sessions_per_replica is None:  # the run gave none: verl's keys stand as it composed them
            return

        rollout = self.config.actor_rollout_ref.rollout
        replica_n = rollout.nnodes * rollout.n_gpus_per_node // rollout.tensor_model_parallel_size

        if min(replica_n, sizes.sessions_per_replica, sizes.seqs_per_session, sizes.seqs_per_agent_worker) < 1:
            raise ValueError("rollout replica and run_sizes counts must be positive")
        if replica_n * sizes.sessions_per_replica < rollout.n:
            raise ValueError("run_sizes must allow at least one whole GRPO group: "
                             "replicas * sessions_per_replica must be >= rollout.n")

        rollout.max_num_seqs = sizes.seqs_per_session * sizes.sessions_per_replica
        decode_cap = getattr(sizes, "max_num_seqs_per_replica", None)
        if decode_cap is not None:
            if isinstance(decode_cap, bool) or not isinstance(decode_cap, int) or decode_cap < 1:
                raise ValueError("max_num_seqs_per_replica must be a positive integer or null")
            rollout.max_num_seqs = min(rollout.max_num_seqs, decode_cap)
        rollout.agent.num_workers = (replica_n * rollout.max_num_seqs + sizes.seqs_per_agent_worker - 1) // sizes.seqs_per_agent_worker
        self.config.trainer.v1.sampler.max_inflight_sessions = replica_n * sizes.sessions_per_replica
