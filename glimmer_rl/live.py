"""Publish the latest decision for the read-only run viewer."""
from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from .reward import potential


def potential_detail(state, cfg):
    if state is None:
        return None
    placed = cfg.placed_weight * state.n_satisfied if cfg.use_subgoal else 0.0
    holding = cfg.holding_weight if cfg.use_subgoal and state.holding_target else 0.0
    lifted = (cfg.lifted_weight if cfg.use_subgoal and state.holding_target
              and state.lift_height_m >= cfg.lift_threshold_m else 0.0)
    def distance(value, weight):
        return -weight * min(1.0, float(value) / cfg.distance_scale_m) if cfg.use_dense and value is not None else 0.0
    return {"placed": placed, "holding": holding, "lifted": lifted,
            "reach": distance(state.reach_distance_m, cfg.reach_weight),
            "carry": distance(state.carry_distance_m, cfg.carry_weight),
            "total": potential(state, cfg)}


def publish(cfg, env, observations, replies, *, phase, result=None, kl=None, previous_state=None):
    """Atomically replace a snapshot; images are the actual policy inputs."""
    history = []
    keep_from = len(observations) - cfg.policy.image_history
    for i, obs in enumerate(observations):
        images = []
        if i >= keep_from:
            for frame in obs.images:
                buf = io.BytesIO()
                Image.fromarray(frame).save(buf, format="PNG")
                images.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
        history.append({"text": obs.text, "images": images,
                        "reply": replies[i] if i < len(replies) else None})

    state = env._prev
    snapshot = {
        "timestamp": time.time(), "phase": phase,
        "task": {"benchmark": cfg.task.benchmark, "task_id": cfg.task.task_id,
                 "init_state_id": cfg.task.init_state_id},
        "system_prompt": env.system_prompt, "history": history,
        "camera_names": list(cfg.task.camera_names),
        "state_after" if result is not None else "state_before": asdict(state) if state is not None else None,
        "potential_after" if result is not None else "potential_before": potential(state, cfg.reward) if state is not None else None,
        "reward_config": asdict(cfg.reward),
        "potential_detail_after" if result is not None else "potential_detail_before": potential_detail(state, cfg.reward),
    }
    if result is not None:
        snapshot["state_before"] = asdict(previous_state) if previous_state is not None else None
        snapshot["potential_before"] = potential(previous_state, cfg.reward) if previous_state is not None else None
        snapshot["potential_detail_before"] = potential_detail(previous_state, cfg.reward)
        snapshot["decision"] = {
            "reply": replies[-1], "reward": result.reward,
            "parts": result.parts, "kl_penalty": kl,
            "training_reward": result.reward - kl if kl is not None else None,
            "info": result.info, "done": result.done, "outcome": result.outcome,
            "success": result.success,
        }
    path = Path(cfg.run_dir) / "live.json"
    if result is None and path.exists():
        try:
            old = json.loads(path.read_text())
            previous = old if "decision" in old else old.get("previous_decision")
            if previous:
                snapshot["previous_decision"] = {key: previous.get(key) for key in (
                    "decision", "state_before", "state_after", "potential_detail_before", "potential_detail_after")}
        except (OSError, ValueError):
            pass
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(snapshot))
    temp.replace(path)
