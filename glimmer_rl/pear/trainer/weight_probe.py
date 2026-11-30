"""Bounded, detached measurements of model use and local FSDP adapter updates.

These are samples of activations/parameters, not causal attribution or a claim
that an individual weight was selected. No full model/activation is copied and
no FSDP all-gather or extra distributed collective is performed.
"""
import json
import math
import os
from pathlib import Path
import re
import socket

import torch


def region(name):
    """Stable component/layer labels across PEFT, FSDP and HF names."""
    if "mtp" in name.split("."):
        return "mtp"
    if any(key in name for key in ("vision_adapter", "vision_projection", "visual.merger", "perception_emb_norm")):
        return "vision_connector"
    if "vision_tower" in name or "visual" in name.split("."):
        block = re.search(r"(?:blocks|layers)\.(\d+)", name)
        return "vision" + (f"/layer_{int(block[1]):02d}" if block else "")
    if "lm_head" in name.split("."):
        return "output_head"
    if "language_model" in name.split("."):
        layer = re.search(r"layers\.(\d+)", name)
        if layer:
            part = next((p for p in ("linear_attn", "self_attn", "mlp") if p in name.split(".")), "block")
            return f"language/layer_{int(layer[1]):02d}/{part}"
        return "language/embeddings_norm"
    return "other"


def source_weight(name):
    """Map PEFT factors/wrappers back to the frozen HF tensor's coordinates."""
    name = name.removeprefix("base_model.model.")
    return re.sub(r"\.lora_[AB]\.\w+\.weight$", ".weight", name).replace(".base_layer.", ".")


def local_tensor(tensor):
    tensor = tensor.detach()
    # DTensor.to_local() does not gather the other ranks' shards.
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def bounded_sample(tensor, limit):
    tensor = local_tensor(tensor)
    if tensor.numel() == 0:
        return torch.empty(0, device=tensor.device, dtype=torch.float32)
    if tensor.ndim == 0:
        return tensor.reshape(1).float()
    # Advanced indexing also bounds the copy for non-contiguous activations;
    # flatten/reshape could otherwise first materialize the entire output.
    positions = torch.linspace(0, tensor.numel() - 1, min(limit, tensor.numel()),
                               device=tensor.device, dtype=torch.float64).long()
    coordinates = torch.unravel_index(positions, tensor.shape)
    return tensor[coordinates].float()


def sample_stats(sample):
    if not sample.numel():
        return {"sample_count": 0, "nonfinite_count": 0}
    finite = torch.isfinite(sample)
    clean = sample[finite].double()
    stats = {"sample_count": sample.numel(), "nonfinite_count": int((~finite).sum().item())}
    if clean.numel():
        stats.update(sample_rms=clean.square().mean().sqrt().item(),
                     sample_abs_mean=clean.abs().mean().item(), sample_abs_max=clean.abs().max().item(),
                     sample_nonzero_fraction=(clean != 0).float().mean().item())
    return stats


def first_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)):
        return next((t for item in output if (t := first_tensor(item)) is not None), None)
    if isinstance(output, dict):
        return next((t for item in output.values() if (t := first_tensor(item)) is not None), None)
    return None


class WeightSpaceProbe:
    def __init__(self, module, directory, rank=0, sample_elements=2048):
        self.module, self.rank = module, rank
        self.limit = sample_elements
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.identity = f"{socket.gethostname()}-rank{rank}-pid{os.getpid()}"
        self.path = self.directory / f"metrics-{self.identity}.jsonl"
        self.step, self.global_step, self.active = 1, None, False
        self.seen, self.activations = set(), []
        self.handles = []
        parameters = []
        self.trainable = []
        for name, param in module.named_parameters():
            local = local_tensor(param)
            parameters.append({"name": name, "source_weight": source_weight(name), "region": region(name), "shape": list(param.shape),
                               "local_shape": list(local.shape), "dtype": str(param.dtype),
                               "requires_grad": param.requires_grad,
                               "global_elements": param.numel(), "local_elements": local.numel()})
            if param.requires_grad:
                self.trainable.append((name, param))
        manifest = {"rank": rank, "identity": self.identity, "parameters": parameters,
                    "sample_elements_per_tensor": sample_elements,
                    "activation_scope": "first training microbatch call per selected module per optimizer step",
                    "parameter_scope": "deterministic samples of local shards; replicated shards are not deduplicated",
                    "update_scope": "adapter factor changes; merged delta W = (alpha/r) B A can be reconstructed from saved adapters",
                    "interpretation": "activation magnitude and observed adapter changes, not causal importance"}
        (self.directory / f"manifest-{self.identity}.json").write_text(json.dumps(manifest, indent=2))
        if not self.trainable:
            raise RuntimeError("weight-space logging found no trainable parameters")
        # Probe block boundaries, connectors and embeddings, not every linear
        # operation. Hooks observe existing outputs without changing them.
        pattern = re.compile(r"(?:layers|blocks)\.\d+$|(?:vision_adapter|vision_projection|merger|patch_embed|embed_tokens)$")
        for name, submodule in module.named_modules():
            if pattern.search(name) and region(name) != "other":
                self.handles.append(submodule.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def measure(module, inputs, output):
            if not self.active or name in self.seen:
                return
            tensor = first_tensor(output)
            if tensor is None or not tensor.is_floating_point():
                return
            self.seen.add(name)
            with torch.no_grad():
                self.activations.append({"name": name, "region": region(name),
                                         **sample_stats(bounded_sample(tensor, self.limit))})
        return measure

    def before_step(self):
        """Capture adapter and accumulated-gradient samples before clipping."""
        self.before = {}
        self.gradients = []
        for name, param in self.trainable:
            self.before[name] = bounded_sample(param, self.limit).cpu().clone()
            if param.grad is not None:
                self.gradients.append({"name": name, "region": region(name),
                                       **sample_stats(bounded_sample(param.grad, self.limit))})

    def after_step(self, grad_norm):
        updates = []
        with torch.no_grad():
            for name, param in self.trainable:
                after = bounded_sample(param, self.limit).cpu()
                before = self.before[name]
                delta = after - before
                stats = sample_stats(delta)
                # Ratios for a zero-initialized LoRA B factor are undefined.
                denom = before.double().norm().item()
                if torch.isfinite(delta).all():
                    stats["sample_l2"] = delta.double().norm().item()
                    if denom:
                        stats["relative_sample_l2"] = stats["sample_l2"] / denom
                stats["sample_changed_count"] = int((delta != 0).sum().item())
                updates.append({"name": name, "region": region(name), **stats})
        row = {"rank": self.rank, "identity": self.identity, "optimizer_step": self.step,
               "global_step": int(self.global_step) if self.global_step is not None else None,
               "grad_norm": float(grad_norm) if math.isfinite(float(grad_norm)) else None,
               "activations": self.activations, "gradients": self.gradients, "updates": updates}
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.before.clear()
        self.step += 1
        self.seen.clear()
        self.activations = []

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
