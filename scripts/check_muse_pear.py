#!/usr/bin/env python3
"""Inspect a local Muse checkpoint and PEAR's model stack without loading weights."""
import argparse
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Local Muse checkpoint directory")
    args = parser.parse_args()
    model = args.model.expanduser()
    errors = []
    for name in ("torch", "transformers", "vllm", "verl", "muse-glimmer-rl"):
        try:
            print(f"{name}: {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"{name} is not installed")
    try:
        config = json.loads((model / "config.json").read_text())
        print("model type:", config.get("model_type"))
        print("architectures:", config.get("architectures"))
        if config.get("model_type") != "muse_glimmer":
            errors.append("checkpoint model_type is not muse_glimmer")
        index = json.loads((model / "model.safetensors.index.json").read_text())
        shards = sorted(set(index["weight_map"].values()))
        missing = [name for name in shards if not (model / name).is_file()]
        print(f"checkpoint shards: {len(shards)}; missing: {len(missing)}")
        if missing:
            errors.append("missing shards: " + ", ".join(missing))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"checkpoint inspection failed: {exc}")
    try:
        import torch
        print("CUDA available:", torch.cuda.is_available())
        print("visible GPU count:", torch.cuda.device_count())
    except Exception as exc:
        errors.append(f"PyTorch check failed: {exc}")
    try:
        from transformers import AutoConfig, AutoProcessor, AutoModelForImageTextToText
        cfg = AutoConfig.from_pretrained(str(model), local_files_only=True)
        processor = AutoProcessor.from_pretrained(str(model), local_files_only=True)
        print("Transformers config:", type(cfg).__name__)
        print("processor:", type(processor).__name__)
        model_class = AutoModelForImageTextToText._model_mapping[type(cfg)]
        print("Transformers model class:", model_class.__name__)
        print("candidate FSDP block classes:", getattr(model_class, "_no_split_modules", None))
        print("Actual FSDP wrapping must still be verified during trainer initialization.")
    except Exception as exc:
        errors.append(f"Transformers check failed: {type(exc).__name__}: {exc}")
    try:
        from vllm import ModelRegistry
        architecture = "MuseGlimmerForConditionalGeneration"
        supported = architecture in ModelRegistry.get_supported_archs()
        print("vLLM architecture registered:", supported)
        if not supported:
            errors.append(f"vLLM does not register {architecture}")
    except Exception as exc:
        errors.append(f"vLLM check failed: {type(exc).__name__}: {exc}")
    if errors:
        print("\nProblems:")
        for error in errors:
            print("-", error)
        return 1
    print("\nPreflight passed; model execution and training remain untested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
