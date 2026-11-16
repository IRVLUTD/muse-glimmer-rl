#!/usr/bin/env python
"""Compare generation scores, raw logits, and teacher-forced PPO replay.

Run on the GPU server with the same configuration as the failed smoke test.
This diagnostic makes no training updates and does not use W&B.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from glimmer_rl.config import RunConfig
from glimmer_rl.policy import GlimmerPolicy


def summary(a, b):
    delta = (a.float().cpu() - b.float().cpu()).abs()
    if delta.numel() == 0:
        return {'tokens': 0}
    if not torch.isfinite(delta).all():
        return {'tokens': delta.numel(), 'nonfinite': True}
    return {'tokens': delta.numel(), 'mean': float(delta.mean()),
            'median': float(delta.median()),
            'p95': float(torch.quantile(delta, 0.95)),
            'max': float(delta.max()),
            'max_index': int(delta.argmax()),
            'first': float(delta[0]), 'last': float(delta[-1])}


def selected_logprobs(scores, token_ids):
    if len(scores) != token_ids.numel():
        raise RuntimeError('Generation scores do not match the number of output tokens')
    return torch.stack([
        torch.log_softmax(score[0].float(), dim=-1)[token.to(score.device)]
        for score, token in zip(scores, token_ids)
    ]).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--tokens', type=int, default=96)
    args = parser.parse_args()
    cfg = RunConfig.load(args.config)
    cfg.run_dir = Path('runs/logprob-check')
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    if cfg.task.controller == 'llm_libero':
        from glimmer_rl.upstream_env import UpstreamRobotEnv
        env = UpstreamRobotEnv(cfg)
    else:
        from glimmer_rl.libero_env import RobotEnv
        env = RobotEnv(cfg)
    try:
        policy = GlimmerPolicy(cfg.policy, env.system_prompt,
                               tools=getattr(env, 'tools', None))
        obs = env.reset()
        inputs = policy._build([obs], [])
        prompt_len = inputs['input_ids'].shape[1]
        gen_cfg = policy.model.generation_config.to_dict()
        interesting = ('temperature', 'top_p', 'top_k', 'repetition_penalty',
                       'no_repeat_ngram_size', 'min_length', 'min_new_tokens',
                       'forced_bos_token_id', 'forced_eos_token_id', 'suppress_tokens',
                       'begin_suppress_tokens', 'sequence_bias', 'min_p', 'typical_p')
        print('[generation config]', json.dumps({k: gen_cfg.get(k) for k in interesting}), flush=True)
        for cache in (True, False):
            with torch.no_grad():
                out = policy.model.generate(
                    **inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                    max_new_tokens=args.tokens, return_dict_in_generate=True,
                    output_scores=True, output_logits=True, use_cache=cache,
                )
                tokens = out.sequences[0][prompt_len:]
                processed = selected_logprobs(out.scores, tokens)
                raw = selected_logprobs(out.logits, tokens)
                replay, _ = policy.score([obs], [], tokens.detach().cpu(), with_grad=False)
            result = {'use_cache': cache,
                      'processed_vs_raw': summary(processed, raw),
                      'raw_vs_replay': summary(raw, replay),
                      'processed_vs_replay': summary(processed, replay)}
            print('[logprob diagnostic]', json.dumps(result), flush=True)
            del out, processed, raw, replay, tokens
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        env.close()


if __name__ == '__main__':
    main()
