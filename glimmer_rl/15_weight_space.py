#!/usr/bin/env python3
"""Summarize the local pilot's model regions and observed adapter updates.

No model, GPU, W&B credentials or tensor libraries are needed. --require-update
checks that some sampled parameters actually changed with finite diagnostics;
it does not prove checkpoint reload, causal importance or improved task success.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pear.trainer.weight_metrics import WeightMetricReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--require-update", action="store_true")
    args = parser.parse_args()
    directory = args.run_dir / "weight-space"
    manifests = sorted(directory.glob("manifest-*.json"))
    if not manifests:
        parser.error(f"no worker manifests found in {directory}")
    # Logical HF parameter shapes already include the global shape: use one
    # rank, not the sum of identical logical inventories from all FSDP ranks.
    inventory = json.loads(manifests[0].read_text())
    components = defaultdict(lambda: {"parameters": 0, "trainable_parameters": 0})
    for param in inventory["parameters"]:
        item = components[param["region"].split("/")[0]]
        item["parameters"] += param["global_elements"]
        if param["requires_grad"]:
            item["trainable_parameters"] += param["global_elements"]
    metrics = WeightMetricReader(directory).read_metrics()
    passed = (metrics.get("weight_space/worker_update_records", 0) > 0
              and metrics.get("weight_space/changed_parameter_samples", 0) > 0
              and metrics.get("weight_space/nonfinite_samples", 0) == 0
              and metrics.get("weight_space/nonfinite_grad_norm_records", 0) == 0)
    summary = {"components": dict(components), "worker_manifests": len(manifests),
               "observed_finite_parameter_change": passed, "metrics": metrics,
               "scope": "sampled local adapter factors and training activations; not causal attribution or proof of learning"}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Component                   Parameters       Trainable")
    for component, counts in sorted(components.items()):
        print(f"{component:24s} {counts['parameters']:14,d} {counts['trainable_parameters']:14,d}")
    print(f"Worker update records: {metrics.get('weight_space/worker_update_records', 0)}")
    print(f"Changed parameter samples: {metrics.get('weight_space/changed_parameter_samples', 0)}")
    print(f"Finite observed parameter change: {passed}")
    print(f"Details: {directory / 'summary.json'}")
    return int(args.require_update and not passed)


if __name__ == "__main__":
    raise SystemExit(main())
