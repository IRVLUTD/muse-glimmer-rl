"""Stream merged Linear LoRA weights without a full CPU model per FSDP rank.

PEAR's asynchronous transport carries dense HF weights. Materialize one weight
on the device, add the active adapters to a copy, and yield it. Training weights
are never merged/unmerged or moved to the CPU. This supports ordinary PEFT
Linear LoRA, including DTensor shards, not DoRA, embeddings or quantized bases.
"""
import torch


def hf_name(name):
    return name.replace('_fsdp_wrapped_module.', '').removeprefix('base_model.model.').replace('.base_layer.', '.').removeprefix('base_layer.')


def materialize(tensor, device):
    tensor = tensor.detach().to(device)
    return tensor.full_tensor() if hasattr(tensor, 'full_tensor') else tensor


def adapter_layers(module):
    layers = {}
    for name, layer in module.named_modules():
        if not hasattr(layer, 'lora_A') or not hasattr(layer, 'lora_B'):
            continue
        if layer.merged:
            raise ValueError('streamed LoRA export requires unmerged training weights')
        if getattr(layer, 'disable_adapters', False):
            raise ValueError('streamed LoRA export requires active adapters')
        for adapter in layer.active_adapters:
            if getattr(layer, 'use_dora', {}).get(adapter, False):
                raise ValueError('streamed LoRA export does not support DoRA')
            if adapter not in layer.lora_A or adapter not in layer.lora_B:
                raise ValueError(f'missing active Linear adapter {adapter}')
            if layer.lora_A[adapter].bias is not None or layer.lora_B[adapter].bias is not None:
                raise ValueError('streamed LoRA export does not support adapter biases')
        layers[hf_name(f'{name}.base_layer.weight')] = layer
    if not layers:
        raise ValueError('streamed LoRA export found no Linear adapters')
    return layers


@torch.no_grad()
def stream_merged_lora_weights(module, device):
    layers = adapter_layers(module)
    seen = set()
    # FSDP2 state_dict holds DTensor references; it does not gather the model.
    state = module.state_dict()
    for raw_name, shard in state.items():
        if 'lora_' in raw_name or '.adapter_' in raw_name:
            continue
        name = hf_name(raw_name)
        if name in seen:
            raise ValueError(f'duplicate normalized export weight: {name}')
        seen.add(name)
        tensor = materialize(shard, device)
        if name in layers:
            layer = layers[name]
            if tensor.ndim != 2 or not tensor.is_floating_point():
                raise ValueError(f'expected a floating Linear weight: {name}')
            tensor = tensor.clone()
            for adapter in layer.active_adapters:
                a = materialize(layer.lora_A[adapter].weight, device)
                b = materialize(layer.lora_B[adapter].weight, device)
                # Match PEFT's CPU half-precision merge convention. GPU merges
                # use the adapters' own dtype, as PEFT Linear.get_delta_weight.
                cpu_half = a.device.type == 'cpu' and a.dtype in (torch.float16, torch.bfloat16)
                delta = (b.float() @ a.float()) if cpu_half else (b @ a)
                if layer.fan_in_fan_out:
                    delta = delta.T
                delta = (delta * layer.scaling[adapter]).to(tensor.dtype)
                if delta.shape != tensor.shape:
                    raise ValueError(f'LoRA/base shape mismatch for {name}')
                tensor.add_(delta)
                del a, b, delta
            if not torch.isfinite(tensor).all():
                raise ValueError(f'non-finite merged LoRA weight: {name}')
        yield name, tensor
        del tensor
    missing = set(layers) - seen
    if missing:
        raise ValueError(f'LoRA layers missing from exported state: {sorted(missing)}')
