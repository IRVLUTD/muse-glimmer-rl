"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
GAE and the clipped PPO objective, at decision granularity.

One advantage per decision; every response token in that decision shares
it. Clipping applies to per-token probability ratios, and the policy loss
is averaged over response tokens so a long reply does not outweigh a
short one.
"""

from __future__ import annotations

import torch

from .config import PPOConfig


def compute_gae(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    cfg: PPOConfig,
    bootstrap_value: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Generalized advantage estimation over a flat buffer of decisions.

    The buffer can span several episodes, so terminal boundaries must
    stop both the bootstrap and the running sum. Forget that and value
    leaks backwards across episodes: the last decision of a failed
    episode inherits credit from the start of the next one.
    """
    n = len(rewards)
    advantages = [0.0] * n
    running = 0.0

    for t in reversed(range(n)):
        if dones[t]:
            next_value = 0.0
            running = 0.0
        else:
            next_value = values[t + 1] if t + 1 < n else bootstrap_value
        delta = rewards[t] + cfg.gamma * next_value - values[t]
        running = delta + cfg.gamma * cfg.gae_lambda * running
        advantages[t] = running

    returns = [a + v for a, v in zip(advantages, values)]
    return advantages, returns


def policy_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantage: float,
    cfg: PPOConfig,
) -> tuple[torch.Tensor, dict]:
    """Clipped surrogate objective for one decision.

    `old_logprobs` are the behaviour values stored at collection time.
    They must come from the same tokens and the same sampling settings,
    or the ratio is meaningless -- see the note in policy.act().
    """
    if new_logprobs.numel() == 0:
        zero = new_logprobs.sum()          # keeps the graph connected
        return zero, {"clipfrac": 0.0, "approx_kl": 0.0, "ratio": 1.0}

    log_ratio = new_logprobs - old_logprobs.to(new_logprobs.device)
    ratio = log_ratio.exp()
    adv = torch.as_tensor(
        advantage, device=new_logprobs.device, dtype=ratio.dtype
    )

    unclipped = ratio * adv
    clipped = torch.clamp(
        ratio, 1.0 - cfg.clip_policy, 1.0 + cfg.clip_policy
    ) * adv
    loss = -torch.min(unclipped, clipped).mean()

    with torch.no_grad():
        stats = {
            "clipfrac": float(
                ((ratio - 1.0).abs() > cfg.clip_policy).float().mean()
            ),
            # Schulman's k1 estimator. Cheap, and the number to watch:
            # if it climbs past ~0.02 the policy is moving too fast and
            # the ratio has left the region where clipping helps.
            "approx_kl": float((-log_ratio).mean()),
            "ratio": float(ratio.mean()),
        }
    return loss, stats


def value_loss(
    new_value: torch.Tensor,
    old_value: float,
    target_return: float,
    cfg: PPOConfig,
) -> torch.Tensor:
    """Clipped value regression.

    Clipping the value the same way as the policy stops a single update
    from moving the critic far from the estimate the advantages were
    computed against, which would make those advantages stale mid-epoch.
    """
    old = torch.as_tensor(
        old_value, device=new_value.device, dtype=new_value.dtype
    )
    target = torch.as_tensor(
        target_return, device=new_value.device, dtype=new_value.dtype
    )
    clipped = old + torch.clamp(
        new_value - old, -cfg.clip_value, cfg.clip_value
    )
    return 0.5 * torch.max((new_value - target) ** 2, (clipped - target) ** 2)


def kl_penalty(
    behavior_logprobs: torch.Tensor,
    base_logprobs: torch.Tensor,
    cfg: PPOConfig,
) -> float:
    """Reward-space KL against the frozen base model.

    Summed over the decision's response tokens, then subtracted from the
    reward before GAE -- so it propagates through the advantage like any
    other cost rather than constraining a single update.
    """
    if behavior_logprobs.numel() == 0:
        return 0.0
    difference = behavior_logprobs - base_logprobs.to(behavior_logprobs.device)
    return float(cfg.kl_coef * difference.sum())


def normalize(values: list[float]) -> list[float]:
    """Zero-mean, unit-variance advantages across the update batch.

    With one backward pass per decision this is the only thing keeping
    gradient scale stable between updates. Guarded for the degenerate
    case where every decision got the same advantage.
    """
    if not values:
        return []
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = variance ** 0.5
    if std < 1e-8:
        return [0.0 for _ in values]
    return [(v - mean) / (std + 1e-8) for v in values]
