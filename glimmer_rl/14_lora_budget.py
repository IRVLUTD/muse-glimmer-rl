#!/usr/bin/env python3
"""Count the Qwen pilot's adapters from headers; no weights or GPU are loaded."""
import argparse
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("memory_budget", Path(__file__).with_name("12_memory_budget.py"))
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)


def adapter_inventory(model, pattern, rank):
    if rank < 1:
        raise ValueError("rank must be positive")
    matches = []
    for name, item in budget.checkpoint_tensors(model):
        if name.endswith(".weight") and re.fullmatch(pattern, name.removesuffix(".weight")):
            if len(item["shape"]) != 2:
                raise ValueError(f"expected a linear weight matrix: {name}")
            outputs, inputs = item["shape"]
            matches.append({"module": name.removesuffix(".weight"), "shape": item["shape"],
                            "adapter_parameters": rank * (inputs + outputs)})
    if not matches:
        raise ValueError("no checkpoint weights match the configured LoRA targets")
    return matches


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()
    import yaml
    profile = yaml.safe_load((ROOT / "pear/models/qwen_lora_ada/config.yaml").read_text())
    cfg = profile["actor_rollout_ref"]["model"]
    try:
        rows = adapter_inventory(args.model.expanduser(), cfg["target_modules"], cfg["lora_rank"])
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    count = sum(row["adapter_parameters"] for row in rows)
    print(f"Rank: {cfg['lora_rank']}; alpha: {cfg['lora_alpha']}; scale: {cfg['lora_alpha']/cfg['lora_rank']:g}")
    print(f"Matched linear modules: {len(rows)}")
    print(f"Estimated trainable adapter parameters: {count:,}")
    print(f"FP32 adapter weights + gradients + two moments: {count * 16 / 2**30:.3f} GiB")
    print("Frozen base weights, activations and rollout KV caches still require separate memory.")
    print("Vision, MLP, MTP and output-head weights are excluded from these targets.")
    for row in rows[:8]:
        print(row["module"], row["shape"], "->", row["adapter_parameters"])
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"rank": cfg["lora_rank"], "alpha": cfg["lora_alpha"],
                                           "adapter_parameters": count, "modules": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
