"""Collect each local worker's bounded diagnostics into the trainer's W&B run.

The single-node pilot shares run_dir. Raw per-rank observations are retained:
chart means are observation means, not global FSDP norms or attribution.
"""
from collections import defaultdict
import json
from pathlib import Path


class WeightMetricReader:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.positions = {}

    def inventory_metrics(self):
        manifests = sorted(self.directory.glob("manifest-*.json"))
        if not manifests:
            return {}
        inventory = json.loads(manifests[0].read_text())
        counts = defaultdict(lambda: [0, 0])
        for param in inventory["parameters"]:
            item = counts[param["region"].split("/")[0]]
            item[0] += param["global_elements"]
            if param["requires_grad"]:
                item[1] += param["global_elements"]
        metrics = {}
        for scope, (total, trainable) in counts.items():
            metrics[f"weight_space/inventory/{scope}/parameters"] = total
            metrics[f"weight_space/inventory/{scope}/trainable_parameters"] = trainable
            metrics[f"weight_space/inventory/{scope}/trainable_fraction"] = trainable / total if total else 0
        return metrics

    def read_metrics(self):
        values = defaultdict(list)
        records = 0
        changed = nonfinite = 0
        nonfinite_norms = 0
        for path in sorted(self.directory.glob("metrics-*.jsonl")):
            with path.open() as stream:
                stream.seek(self.positions.get(str(path), 0))
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith("\n"):
                        stream.seek(offset)
                        break
                    row = json.loads(line)
                    records += 1
                    nonfinite_norms += row.get("grad_norm", 0) is None
                    for kind in ("activations", "gradients", "updates"):
                        for item in row[kind]:
                            # Component and layer views of the same measurements.
                            scopes = {item["region"], item["region"].split("/")[0]}
                            for scope in scopes:
                                for metric in ("sample_rms", "sample_abs_mean", "sample_abs_max", "sample_nonzero_fraction",
                                               "sample_l2", "relative_sample_l2"):
                                    if metric in item:
                                        values[f"weight_space/{scope}/{kind}/{metric}_mean"].append(item[metric])
                            nonfinite += item.get("nonfinite_count", 0)
                            if kind == "updates":
                                changed += item.get("sample_changed_count", 0)
                self.positions[str(path)] = stream.tell()
        metrics = {name: sum(items) / len(items) for name, items in values.items()}
        if records:
            metrics.update({"weight_space/worker_update_records": records,
                            "weight_space/changed_parameter_samples": changed,
                            "weight_space/nonfinite_grad_norm_records": nonfinite_norms,
                            "weight_space/nonfinite_samples": nonfinite})
        return metrics


def log_artifact(directory):
    """Attach the manifests and scalar records to the existing driver W&B run."""
    import wandb
    if wandb.run is None:
        return
    artifact = wandb.Artifact(f"{wandb.run.id}-weight-space", type="diagnostics", metadata={
        "scope": "training forwards and sampled local adapter shards",
        "interpretation": "not causal attribution; chart means are observation means"})
    files = sorted(Path(directory).glob("*.json")) + sorted(Path(directory).glob("*.jsonl"))
    for path in files:
        artifact.add_file(str(path), name=path.name)
    if files:
        wandb.run.log_artifact(artifact)
