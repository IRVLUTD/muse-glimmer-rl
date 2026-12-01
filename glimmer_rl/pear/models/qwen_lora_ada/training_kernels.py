"""PEAR's portable head/forward for the frozen-head Ada LoRA actor."""
from pear.models.kernels import TrainingKernels


class QwenLoRATrainingKernels(TrainingKernels):
    CHUNK_ROWS = 128

    @classmethod
    def install(cls, module, fp32_residual, use_fused_kernels, fused_kernels_backend):
        if module.config.model_type != "qwen3_5":
            raise ValueError("the local LoRA head requires dense Qwen3.5")
        if not use_fused_kernels or fused_kernels_backend != "torch":
            raise ValueError("the local LoRA head requires fused kernels with impl_backend=torch")
        # These are the original PEAR implementations, without selecting its
        # Hopper/Blackwell GPU backend or changing the robot-use protocol.
        from pear.models.qwen3_5.trainer.forward_with_torch_backend import ForwardWithTorchBackend
        from pear.models.qwen3_5.trainer.head import Fp32Head, Fp32HeadLogProbs
        Fp32HeadLogProbs.CHUNK_ROWS = cls.CHUNK_ROWS
        Fp32Head.install(module.lm_head)
        ForwardWithTorchBackend.install(type(module))

    @classmethod
    def check_config(cls, engine_config):
        raise ValueError("QwenLoRATrainingKernels uses use_gpu_backend=false")

    @classmethod
    def check_model(cls, module, use_remove_padding, use_fused_kernels, fused_kernels_backend):
        if not use_remove_padding or not use_fused_kernels or fused_kernels_backend != "torch":
            raise ValueError("the local LoRA actor requires the packed fused torch path")

    @classmethod
    def install_gpu_backend(cls, module):
        raise ValueError("no Hopper/Blackwell GPU backend is used by the Ada recipe")

    @classmethod
    def install_checkpointing(cls, module):
        raise ValueError("the Ada recipe uses the standard veRL checkpoint/offload path")

    @classmethod
    def run_checked(cls, run, before_rerun):
        return run()
