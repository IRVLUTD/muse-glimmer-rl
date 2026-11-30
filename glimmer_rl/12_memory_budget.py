#!/usr/bin/env python3
"""Estimate full-model storage from safetensors headers, without loading weights.

Adam moments assume all floating-point checkpoint tensors are trainable with
two float32 moments. This is a planning estimate, not a measured peak. Buffers,
frozen parameters and tied weights can change it. Shards on one host still share
that host's total RAM; streaming saves device residency, not total state storage.
"""
import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path
import struct


def checkpoint_tensors(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())
    for shard in sorted(set(index["weight_map"].values())):
        with (model / shard).open("rb") as handle:
            size_bytes = handle.read(8)
            if len(size_bytes) != 8:
                raise ValueError(f"truncated safetensors file: {shard}")
            header_size = struct.unpack("<Q", size_bytes)[0]
            if header_size > 100 * 2**20:
                raise ValueError(f"unexpected header size: {shard}")
            header = json.loads(handle.read(header_size))
        for name, item in header.items():
            if name == "__metadata__" or index["weight_map"].get(name) != shard:
                continue
            if not item["dtype"].startswith(("F", "BF")):
                continue
            shape = item["shape"]
            if any(not isinstance(n, int) or n < 0 for n in shape):
                raise ValueError(f"invalid tensor shape: {name}")
            yield name, item


def inspect_checkpoint(model):
    groups = Counter()
    for name, item in checkpoint_tensors(model):
        groups[".".join(name.split(".")[:2])] += prod(item["shape"])
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    args = ap.parse_args()
    try:
        groups = inspect_checkpoint(args.model.expanduser())
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    elements = sum(groups.values())
    for name, count in groups.most_common():
        print(f"{name}: {count:,} floating-point tensor elements")
    print(f"\nTotal: {elements:,} floating-point checkpoint elements")
    print(f"Weights at BF16: {elements * 2 / 2**30:.2f} GiB per model copy")
    print(f"Weights at FP32: {elements * 4 / 2**30:.2f} GiB per model copy")
    moments_gib = elements * 8 / 2**30
    print(f"Two FP32 Adam moments, all-float trainable assumption: {moments_gib:.2f} GiB")
    print("These estimates exclude gradients, activations, KV caches, communication and staging buffers.")
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = {line.split(':')[0]: int(line.split()[1]) for line in meminfo.read_text().splitlines()}
        available = values["MemAvailable"] / 2**20
        print(f"Host available RAM: {available:.2f} GiB (cgroup limits may be lower)")
        if moments_gib > available:
            print("MEMORY WARNING: assumed Adam moments alone exceed this host's available RAM.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
