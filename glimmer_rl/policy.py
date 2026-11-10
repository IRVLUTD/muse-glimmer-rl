"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Muse Glimmer + LoRA + value head.

PPO compares the probability of the tokens the robot actually received,
under the old policy and the new one. So act() stores token IDs, not
text, and score() replays those exact IDs. Re-tokenizing a decoded
string is not guaranteed to give the same tokens back.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
from PIL import Image

from .config import PolicyConfig
from .libero_env import Observation


@dataclass
class ActResult:
    reply: str
    response_ids: torch.Tensor   # [R] on cpu
    logprobs: torch.Tensor       # [R] on cpu, under the behavior policy
    value: float


class GlimmerPolicy:
    def __init__(self, cfg: PolicyConfig, system_prompt: str, device: str = "cuda"):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.cfg = cfg
        self.system_prompt = system_prompt
        self.device = device
        dtype = getattr(torch, cfg.dtype)

        quant = None
        if cfg.load_in_4bit:
            from transformers import BitsAndBytesConfig
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        self.processor = AutoProcessor.from_pretrained(cfg.model_path)
        base = AutoModelForVision2Seq.from_pretrained(   # CHECK model class
            cfg.model_path,
            quantization_config=quant,
            torch_dtype=dtype,
            device_map="auto",
        )

        self.model = get_peft_model(base, LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_targets),
            task_type="CAUSAL_LM",
        ))

        hidden = getattr(base.config, "text_config", base.config).hidden_size
        # fp32: a 4-bit scalar regression head is too noisy to give
        # stable advantages.
        self.value_head = nn.Linear(hidden, 1, dtype=torch.float32).to(device)
        nn.init.zeros_(self.value_head.bias)
        nn.init.normal_(self.value_head.weight, std=0.01)

    def trainable_parameters(self):
        yield from (p for p in self.model.parameters() if p.requires_grad)
        yield from self.value_head.parameters()

    @contextmanager
    def base_only(self):
        """Frozen reference policy: LoRA off."""
        with self.model.disable_adapter():
            yield

    # -- prompt ---------------------------------------------------------

    def _build(self, observations: list[Observation], replies: list[str]):
        """Chat: system, then obs/reply/obs/... ending on the newest obs.

        Only the last `image_history` observations keep their images;
        older ones keep their text. Two 256x256 frames per observation
        would blow the context budget by mid-episode otherwise.
        """
        assert len(replies) == len(observations) - 1, "one reply between observations"

        keep_from = len(observations) - self.cfg.image_history
        images: list[Image.Image] = []
        messages = [{"role": "system", "content": [
            {"type": "text", "text": self.system_prompt}]}]

        for i, obs in enumerate(observations):
            content = [{"type": "text", "text": obs.text}]
            if i >= keep_from:
                for frame in obs.images:
                    images.append(Image.fromarray(frame))
                    content.append({"type": "image"})   # CHECK placeholder
            messages.append({"role": "user", "content": content})
            if i < len(replies):
                messages.append({"role": "assistant", "content": [
                    {"type": "text", "text": replies[i]}]})

        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        return self.processor(
            text=text, images=images or None, return_tensors="pt"
        ).to(self.device)

    # -- acting ---------------------------------------------------------

    @torch.no_grad()
    def act(self, observations: list[Observation], replies: list[str]) -> ActResult:
        inputs = self._build(observations, replies)
        prompt_len = inputs["input_ids"].shape[1]

        out = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            top_k=0,
            max_new_tokens=self.cfg.max_new_tokens,
            return_dict_in_generate=True,
            output_scores=True,
        )
        response_ids = out.sequences[0][prompt_len:]

        # With temperature 1 / top_p 1 / top_k 0 no logits warper runs,
        # so `scores` are raw logits and log_softmax gives the true
        # sampling log-probs. Change those three and this is silently
        # wrong -- the ratio in ppo.py stops meaning anything.
        if len(out.scores):
            stacked = torch.stack([s[0].float() for s in out.scores])
            logprobs = torch.log_softmax(stacked, dim=-1).gather(
                -1, response_ids.unsqueeze(-1)
            ).squeeze(-1)
        else:
            logprobs = torch.zeros(0)

        value = self._value(inputs)
        reply = self.processor.tokenizer.decode(
            response_ids, skip_special_tokens=True
        )
        return ActResult(
            reply=reply,
            response_ids=response_ids.detach().cpu(),
            logprobs=logprobs.detach().cpu(),
            value=value,
        )

    @torch.no_grad()
    def _value(self, inputs) -> float:
        out = self.model(**inputs, output_hidden_states=True)
        return float(self.value_head(out.hidden_states[-1][0, -1].float()).squeeze())

    # -- scoring for the update -----------------------------------------

    def score(
        self,
        observations: list[Observation],
        replies: list[str],
        response_ids: torch.Tensor,
        *,
        with_grad: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-probs [R] and value, for stored tokens under this policy."""
        ctx = torch.enable_grad() if with_grad else torch.no_grad()
        with ctx:
            inputs = self._build(observations, replies)
            prompt_len = inputs["input_ids"].shape[1]
            response = response_ids.to(self.device).unsqueeze(0)

            kwargs = dict(inputs)
            kwargs["input_ids"] = torch.cat([inputs["input_ids"], response], dim=1)
            if "attention_mask" in kwargs:
                kwargs["attention_mask"] = torch.ones_like(kwargs["input_ids"])

            out = self.model(**kwargs, output_hidden_states=True)
            logits = out.logits[0].float()

            # Predicting token t uses the logits at position t-1.
            window = logits[prompt_len - 1 : -1]
            token_logprobs = torch.log_softmax(window, dim=-1).gather(
                -1, response[0].unsqueeze(-1)
            ).squeeze(-1)

            value = self.value_head(
                out.hidden_states[-1][0, prompt_len - 1].float()
            ).squeeze()
            return token_logprobs, value