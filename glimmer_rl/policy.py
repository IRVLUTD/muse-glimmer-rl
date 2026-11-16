"""
author: May Lynn Espinola
email : maylynnespinola {at} gmail {dot} com
Muse Glimmer + LoRA + value head.

PPO compares the probability of the tokens the robot actually received,
under the old policy and the new one. So act() stores token IDs, not
text, and score() replays those exact IDs. Re-tokenizing a decoded
string is not guaranteed to give the same tokens back.

Device handling: with device_map="auto" the model is SHARDED across
GPUs, so there is no single "the" device. Three distinct ones matter --
where inputs go, where the final hidden states land, and where loss
tensors live -- and conflating them is what produces
"Expected all tensors to be on the same device" partway through run.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
from PIL import Image

from .config import PolicyConfig
from .libero_env import Observation
from .toolcall import parse_tool_call

# Characters of an unparseable reply kept in the history. A cut-off
# reply can be thousands of tokens of reasoning; re-reading all of it
# on every later call would crowd out the observations.
_INVALID_TAIL = 2000


@dataclass
class ActResult:
    reply: str                   # raw text, special tokens kept
    response_ids: torch.Tensor   # [R] on cpu
    logprobs: torch.Tensor       # [R] on cpu, under the behavior policy
    value: float
    truncated: bool = False      # hit max_new_tokens before finishing


def _first_device(module, fallback: torch.device) -> torch.device:
    """Device holding the input embeddings -- where inputs must start."""
    try:
        return next(module.get_input_embeddings().parameters()).device
    except (AttributeError, StopIteration):
        return fallback


def _last_device(module, fallback: torch.device) -> torch.device:
    """Device holding the final hidden states.

    Normally the output embedding's device. When a model ties or omits
    that, fall back to the highest-numbered device in the shard map,
    which is where the last decoder block ends up under "auto".
    """
    try:
        output = module.get_output_embeddings()
        if output is not None:
            return next(output.parameters()).device
    except (AttributeError, StopIteration):
        pass

    shard_map = getattr(module, "hf_device_map", None) or {}
    gpus = [v for v in shard_map.values() if isinstance(v, int)]
    if gpus:
        return torch.device(f"cuda:{max(gpus)}")
    return fallback


class GlimmerPolicy:
    def __init__(
        self,
        cfg: PolicyConfig,
        system_prompt: str,
        device: str | None = None,
        *,
        tools: list | None = None,
    ):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.cfg = cfg
        self.system_prompt = system_prompt
        # OpenAI-format tool schemas, given to the chat template as native
        # tools (the LLM-LIBERO structure). None = plain-text calls.
        self.tools = tools

        cuda = torch.cuda.is_available()
        self.device = torch.device(
            device if device is not None else ("cuda" if cuda else "cpu")
        )
        dtype = getattr(torch, cfg.dtype)
        if not cuda and dtype is torch.bfloat16:
            # bf16 on CPU is supported but glacially slow, and some ops
            # are unimplemented. Only relevant for debugging off-GPU.
            dtype = torch.float32

        quant = None
        if cfg.load_in_4bit:
            if not cuda:
                # bitsandbytes needs CUDA. Fail here with a clear reason
                # rather than deep inside from_pretrained.
                raise RuntimeError(
                    "load_in_4bit requires CUDA. Set policy.load_in_4bit=false "
                    "to run on CPU (slow, debugging only)."
                )
            from transformers import BitsAndBytesConfig
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                # MuseGlimmerVisionPatchEmbedder casts pixels to this
                # layer's weight dtype. A 4-bit weight is stored as uint8,
                # which causes its output to reach LayerNorm as bytes.
                llm_int8_skip_modules=["patch_embedding"],
            )

        load_kwargs = dict(
            quantization_config=quant,
            dtype=dtype,
            device_map=cfg.device_map if cuda else None,
        )
        if cfg.max_memory_gb and cuda:
            # Per-GPU cap, e.g. (40, 40) to leave headroom on 48GB cards
            # for activations and the perception services. "cpu" is the
            # overflow target: without it accelerate may refuse to place
            # the model at all instead of offloading.
            load_kwargs["max_memory"] = {
                i: f"{int(gb)}GiB" for i, gb in enumerate(cfg.max_memory_gb)
            }
            load_kwargs["max_memory"]["cpu"] = f"{int(cfg.cpu_offload_gb)}GiB"
        if cfg.attn_implementation:
            load_kwargs["attn_implementation"] = cfg.attn_implementation

        self.processor = AutoProcessor.from_pretrained(cfg.model_path)
        base = AutoModelForImageTextToText.from_pretrained(
            cfg.model_path, **load_kwargs
        )
        if not cuda:
            base = base.to(self.device)

        # Every token that legitimately ends a reply. A reply that reaches
        # max_new_tokens without one of these was cut off.
        self._eos_ids: set[int] = set()
        for ids in (self.processor.tokenizer.eos_token_id,
                    getattr(base.generation_config, "eos_token_id", None)):
            if ids is not None:
                self._eos_ids.update(ids if isinstance(ids, (list, tuple)) else [ids])

        # Where inputs go in, and where hidden states come out. With one
        # GPU these are the same; sharded they are not.
        self.input_device = _first_device(base, self.device)
        self.value_device = _last_device(base, self.device)

        if cfg.gradient_checkpointing:
            # Recomputes activations in the backward pass: roughly 30-40%
            # slower, but it is usually the difference between fitting a
            # long multimodal prompt and not. use_cache must be off or
            # the two fight; generate() re-enables it below.
            base.gradient_checkpointing_enable()
            base.config.use_cache = False
            if hasattr(base, "enable_input_require_grads"):
                # Without this the checkpointed graph has no grad path
                # back through a frozen embedding layer, and LoRA
                # receives no gradient at all.
                base.enable_input_require_grads()

        self.model = get_peft_model(base, LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.lora_targets),
            task_type="CAUSAL_LM",
        ))
        # Generation and teacher-forced PPO scoring must use identical
        # dropout behavior. Eval mode does not disable gradients.
        self.model.eval()

        hidden = getattr(base.config, "text_config", base.config).hidden_size
        # fp32, and on the device where the final hidden states live --
        # not cuda:0. A 4-bit scalar regression head is too noisy to give
        # stable advantages, and a head on the wrong shard errors on the
        # first value computation.
        self.value_head = nn.Linear(hidden, 1, dtype=torch.float32).to(
            self.value_device
        )
        nn.init.zeros_(self.value_head.bias)
        nn.init.normal_(self.value_head.weight, std=0.01)

    # -- introspection ---------------------------------------------------

    def summary(self) -> dict:
        """What actually got loaded where. Print this once per run."""
        trainable = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        info = {
            "cuda": torch.cuda.is_available(),
            "n_gpus": torch.cuda.device_count(),
            "input_device": str(self.input_device),
            "value_device": str(self.value_device),
            "trainable_params": trainable,
            "4bit": self.cfg.load_in_4bit,
            "gradient_checkpointing": self.cfg.gradient_checkpointing,
        }
        shard_map = getattr(self.model.base_model.model, "hf_device_map", None)
        if shard_map:
            info["shards"] = len(set(shard_map.values()))
        if torch.cuda.is_available():
            info["gpu_mem_gb"] = [
                round(torch.cuda.memory_allocated(i) / 2**30, 1)
                for i in range(torch.cuda.device_count())
            ]
        return info

    def trainable_parameters(self):
        yield from (p for p in self.model.parameters() if p.requires_grad)
        yield from self.value_head.parameters()

    @contextmanager
    def base_only(self):
        """Frozen reference policy: LoRA off."""
        with self.model.disable_adapter():
            yield

    @contextmanager
    def optimization_mode(self):
        """Activate checkpointed training layers while keeping dropout off.

        Transformers checkpointing layers check module.training, so a
        model left in eval mode will not checkpoint even when enabled.
        """
        self.model.train()
        for module in self.model.modules():
            if isinstance(module, nn.modules.dropout._DropoutNd):
                module.eval()
        try:
            yield
        finally:
            self.model.eval()

    # -- prompt ---------------------------------------------------------

    def _plain(self, reply: str, tail: int | None = None) -> str:
        """A raw reply as plain history text: special tokens dropped,
        optionally only its last `tail` characters."""
        tokenizer = self.processor.tokenizer
        ids = tokenizer(reply, add_special_tokens=False)["input_ids"]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        return text[-tail:] if tail else text

    def _messages(self, observations: list[Observation], replies: list[str]):
        """The conversation, in the LLM-LIBERO agent's structure.

            system     the protocol prompt
            user       goal + first observation + labelled camera frames
            assistant  one tool call            (reasoning is not kept)
            tool       the tool result
            user       "New observation." + labelled camera frames
            ...

        Frames older than `image_history` observations are replaced by
        the upstream stub "[N camera frame(s) elided]". Returns the
        messages and the images they reference, in order.
        """
        assert len(replies) == len(observations) - 1, "one reply between observations"

        keep_from = len(observations) - self.cfg.image_history
        images: list[Image.Image] = []

        def frames(i: int) -> list[dict]:
            obs = observations[i]
            if not obs.images:
                return []
            if i < keep_from:
                return [{"type": "text",
                         "text": f"[{len(obs.images)} camera frame(s) elided]"}]
            parts = []
            for k, frame in enumerate(obs.images):
                if k < len(obs.cameras):
                    parts.append({"type": "text", "text": f"camera {obs.cameras[k]!r}:"})
                images.append(Image.fromarray(frame))
                parts.append({"type": "image"})
            return parts

        first = observations[0]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": first.text}] + frames(0)},
        ]
        for i, reply in enumerate(replies):
            obs = observations[i + 1]
            if self.tools is None:
                # Simplified controller: calls are plain text.
                messages.append({"role": "assistant",
                                 "content": [{"type": "text", "text": self._plain(reply)}]})
                messages.append({"role": "user",
                                 "content": [{"type": "text", "text": obs.text}] + frames(i + 1)})
                continue

            # The env decided whether this reply counted; do not re-decide
            # here, or a call found inside a cut-off reply would appear in
            # the history although it never ran.
            call = None if obs.invalid_reply else parse_tool_call(reply)
            if call is None:
                name = "invalid_reply"
                messages.append({"role": "assistant",
                                 "content": self._plain(reply, _INVALID_TAIL)})
            else:
                name, arguments = call
                messages.append({"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function",
                     "function": {"name": name, "arguments": arguments}}]})
            messages.append({"role": "tool", "name": name, "content": obs.text})
            shown = frames(i + 1)
            if shown:
                messages.append({"role": "user", "content":
                                 [{"type": "text", "text": "New observation."}] + shown})
        return messages, images

    def _build(self, observations: list[Observation], replies: list[str]):
        messages, images = self._messages(observations, replies)
        kwargs = {}
        if self.tools:
            kwargs["tools"] = self.tools
        if self.cfg.reasoning:
            kwargs["reasoning_strength"] = self.cfg.reasoning
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **kwargs
        )
        # Inputs go to the FIRST shard, not self.device: under "auto" the
        # embedding layer may be on cuda:1 while cuda:0 holds nothing.
        return self.processor(
            text=text, images=images or None, return_tensors="pt"
        ).to(self.input_device)

    # -- acting ---------------------------------------------------------

    @torch.no_grad()
    def act(self, observations: list[Observation], replies: list[str]) -> ActResult:
        inputs = self._build(observations, replies)
        prompt_len = inputs["input_ids"].shape[1]

        # KV cache on for generation even when gradient checkpointing
        # turned it off for training -- there is no backward pass here
        # and without it every token re-runs the whole prefix.
        out = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            top_k=0,
            max_new_tokens=self.cfg.max_new_tokens,
            max_length=None,
            return_dict_in_generate=True,
            output_scores=True,
            use_cache=True,
        )
        response_ids = out.sequences[0][prompt_len:]

        # With temperature 1 / top_p 1 / top_k 0 no logits warper runs,
        # so `scores` are raw logits and log_softmax gives the true
        # sampling log-probs. Change those three and this is silently
        # wrong -- the ratio in ppo.py stops meaning anything.
        # One step at a time: stacking 4096 steps of a ~200k vocabulary
        # would take several GB on top of the scores themselves.
        if len(out.scores):
            logprobs = torch.stack([
                torch.log_softmax(step[0].float(), dim=-1)[token]
                for step, token in zip(out.scores, response_ids.tolist())
            ])
        else:
            logprobs = torch.zeros(0)

        truncated = (
            response_ids.numel() >= self.cfg.max_new_tokens
            and int(response_ids[-1]) not in self._eos_ids
        )
        value = self._value(inputs)
        # Special tokens are kept: the model's tool-call markers are
        # special tokens, and stripping them is what made the one
        # complete call in the first smoke run unparseable.
        reply = self.processor.tokenizer.decode(
            response_ids, skip_special_tokens=False
        )
        return ActResult(
            reply=reply,
            response_ids=response_ids.detach().cpu(),
            logprobs=logprobs.detach().cpu(),
            value=value,
            truncated=truncated,
        )

    def _forward(self, keep: int, **inputs):
        """Forward pass that keeps only the last `keep` positions.

        Returns (logits [keep, vocab], final hidden state of the first
        kept position). Full-sequence logits over a ~200k vocabulary, and
        output_hidden_states for every layer, each cost several GB on a
        long history; neither is needed. `keep` must be >= 1.
        """
        captured = []
        handle = self.model.get_output_embeddings().register_forward_pre_hook(
            lambda _module, args: captured.append(args[0][0, 0].clone())
        )
        try:
            out = self.model(**inputs, logits_to_keep=keep, use_cache=False)
        finally:
            handle.remove()
        return out.logits[0], captured[0]

    @torch.no_grad()
    def _value(self, inputs) -> float:
        _, hidden = self._forward(1, **inputs)
        return float(self.value_head(self._to_value(hidden)).squeeze())

    def _to_value(self, hidden: torch.Tensor) -> torch.Tensor:
        """Hidden state onto the value head's device, in fp32.

        The .to() is a no-op in the usual case and a cross-device copy
        when the shard map puts the final norm somewhere unexpected.
        Autograd handles the copy, so this stays correct under backward.
        """
        return hidden.to(self.value_device).float()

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
            prompt_ids = inputs["input_ids"]
            response = response_ids.to(prompt_ids.device).unsqueeze(0)

            kwargs = dict(inputs)
            kwargs["input_ids"] = torch.cat([prompt_ids, response], dim=1)
            if "attention_mask" in kwargs:
                kwargs["attention_mask"] = torch.ones_like(kwargs["input_ids"])

            # Kept positions: the last prompt token and every response
            # token. Position k predicts response token k; the final
            # position predicts past the reply and is dropped.
            logits, hidden = self._forward(response.shape[1] + 1, **kwargs)
            window = logits[:-1].float()
            token_logprobs = torch.log_softmax(window, dim=-1).gather(
                -1, response[0].to(window.device).unsqueeze(-1)
            ).squeeze(-1)

            # `hidden` is the last prompt token: the state being valued.
            value = self.value_head(self._to_value(hidden)).squeeze()
            return token_logprobs, value
