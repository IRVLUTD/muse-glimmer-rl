#!/usr/bin/env python3
"""Start a single-node Ray head with separate trainer and rollout resources.

Select GPUs explicitly with CUDA_VISIBLE_DEVICES before starting this script.
Ray assigns disjoint GPU slots; labels do not pin particular physical indices.
Does not stop or replace an existing Ray cluster. Stays in the foreground.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--trainer-gpus", type=int, required=True)
    ap.add_argument("--rollout-gpus", type=int, required=True)
    ap.add_argument("--cpus", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--simulators", type=int, default=2)
    ap.add_argument("--object-store-gib", type=int, default=4)
    ap.add_argument("--port", type=int, default=6379)
    args = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        ap.error("set CUDA_VISIBLE_DEVICES explicitly to GPUs allocated to this run")
    if min(args.trainer_gpus, args.rollout_gpus, args.cpus, args.simulators, args.object_store_gib) < 1:
        ap.error("resource counts must be positive")
    import torch
    count = torch.cuda.device_count()
    if args.trainer_gpus + args.rollout_gpus > count:
        ap.error(f"requested {args.trainer_gpus + args.rollout_gpus} GPUs but only {count} are visible")
    root = Path(__file__).resolve().parents[1]
    work = args.work_dir.expanduser().resolve()
    env = os.environ.copy()
    env["LOCAL_DIR"] = str(work / "cache" / "muse")
    # Keep Ray's UNIX socket directory short enough for Linux's socket path limit.
    env["RAY_TMPDIR"] = str(work / "ray")
    env["PYTHONPATH"] = str(root) + ":" + str(root / "pear/utils/sitecustomize")
    Path(env["RAY_TMPDIR"]).mkdir(parents=True, exist_ok=True)
    resources = {"trainer": args.trainer_gpus, "rollout": args.rollout_gpus, "libero": args.simulators}
    command = [str(Path(sys.executable).parent / "ray"), "start", "--head", "--block",
               "--disable-usage-stats", "--include-dashboard=false", f"--port={args.port}",
               f"--num-cpus={args.cpus}", f"--num-gpus={args.trainer_gpus + args.rollout_gpus}",
               f"--object-store-memory={args.object_store_gib * 2**30}",
               f"--resources={json.dumps(resources)}", f"--temp-dir={env['RAY_TMPDIR']}"]
    shell = 'source "$1/scripts/gpu_process_variables.sh" "$2"; shift 2; exec "$@"'
    return subprocess.call(["bash", "-e", "-c", shell, "muse-ray", str(root), sys.prefix, *command], cwd=root, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
