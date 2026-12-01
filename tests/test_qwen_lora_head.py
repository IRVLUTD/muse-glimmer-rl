"""Frozen-head gradient parity on CPU, and the actual PEAR CUDA path on the server."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]


def cpu_head():
    # Import just the portable autograd class: the full file also contains
    # Triton GPU kernels, unavailable in a local CPU development environment.
    path = ROOT / 'pear/models/qwen3_5/trainer/head.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Fp32HeadLogProbs')
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), namespace)
    head = namespace['Fp32HeadLogProbs']
    head.CHUNK_ROWS = 8
    # CPU torch has no CUDA out_dtype GEMM. FP32 inputs let its ordinary GEMM
    # exercise the same normalization and backward code without emulation.
    head.logits = staticmethod(lambda hidden, weight, temperature: (hidden @ weight.t()) / temperature)
    return head


class FrozenHeadTests(unittest.TestCase):
    def test_frozen_head_preserves_hidden_gradient_without_allocating_weight_gradient(self):
        head = cpu_head()
        torch.manual_seed(7)
        hidden = torch.randn(19, 16, requires_grad=True)
        weight = torch.randn(47, 16)  # frozen, as in the LoRA recipe
        ids = torch.randint(47, (19, 5))
        ids[:, 1] = ids[:, 0]
        coefficients = torch.randn(19, 5)
        entropy_coefficients = torch.randn(19)
        for entropy_has_grad in (False, True):
            with self.subTest(entropy_has_grad=entropy_has_grad):
                log_probs, entropy = head.apply(hidden, weight, ids, 0.7)
                loss = (log_probs * coefficients).sum()
                if entropy_has_grad:
                    loss = loss + (entropy * entropy_coefficients).sum()
                with patch.object(torch, 'zeros', wraps=torch.zeros) as zeros:
                    actual, = torch.autograd.grad(loss, hidden)
                self.assertFalse(any(tuple(call.args[0]) == tuple(weight.shape) for call in zeros.call_args_list))
                reference = (hidden @ weight.t() / 0.7).log_softmax(-1)
                ref_loss = (reference.gather(-1, ids) * coefficients).sum()
                if entropy_has_grad:
                    ref_loss = ref_loss + (-(reference.exp() * reference).sum(-1) * entropy_coefficients).sum()
                expected, = torch.autograd.grad(ref_loss, hidden)
                torch.testing.assert_close(log_probs, reference.gather(-1, ids), rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
                self.assertIsNone(weight.grad)

    @unittest.skipUnless(torch.cuda.is_available(), 'run gpu-check in the server training environment')
    def test_real_cuda_fused_forward_and_frozen_head(self):
        from transformers.modeling_outputs import BaseModelOutput
        from pear.models.qwen_lora_ada.training_kernels import QwenLoRATrainingKernels

        class TinyPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(model_type='qwen3_5')
                self.lm_head = torch.nn.Linear(32, 193, bias=False, device='cuda', dtype=torch.bfloat16)
                self.lm_head.requires_grad_(False)

            def model(self, input_ids, **kwargs):
                return BaseModelOutput(last_hidden_state=self.hidden)

        torch.manual_seed(19)
        model = TinyPolicy()
        QwenLoRATrainingKernels.install(model, False, True, 'torch')
        hidden = torch.randn(1, 273, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        model.hidden = hidden
        labels = torch.randint(193, (1, 273), device='cuda')
        ids = torch.randint(193, (1, 273, 4), device='cuda')
        ids[:, :, 0] = labels
        output = model(input_ids=labels, shift_labels=labels, head_ids=ids)
        loss = output.log_probs.mean() + output.head_log_probs.mean() + 0.03 * output.entropy.mean()
        actual, = torch.autograd.grad(loss, hidden)
        # FP32 accumulation is the head's contract, from the same BF16 values.
        reference = (hidden.float() @ model.lm_head.weight.float().t()).log_softmax(-1)
        ref_loss = (reference.gather(-1, labels.unsqueeze(-1)).mean()
                    + reference.gather(-1, ids).mean()
                    - 0.03 * (reference.exp() * reference).sum(-1).mean())
        expected, = torch.autograd.grad(ref_loss, hidden)
        torch.testing.assert_close(output.log_probs, reference.gather(-1, labels.unsqueeze(-1)).squeeze(-1),
                                   rtol=1e-4, atol=1e-4)
        self.assertLess(float((actual.float() - expected.float()).norm() / expected.float().norm()), 0.02)
        self.assertIsNone(model.lm_head.weight.grad)


if __name__ == '__main__':
    unittest.main()
