"""LocalBackend — run the detector's generation on our own GPUs (tamia / Compute
Canada) with plain transformers + PEFT. Dev-eval only; it never ships in the
notebook (the leaderboard sandbox has no GPU and must use NdifBackend).

Same interface as detector_core.NdifBackend:

    backend.tokenizer(model_id, lora_id=None)            -> tokenizer
    backend.generate(model_id, lora_id, prompts, *,
                     max_new_tokens, token_budget,
                     artifact=None, coefficient=None)    -> list[str]

Steering: forward hooks on the decoder layers wrapping the SAME
sttp_core.apply_sttp the NDIF path uses — one op definition, two transports.
The hook handles both tensor and tuple layer outputs (transformers 5.x returns
plain tensors; older stacks return tuples), so it is correct on any version.

Memory: models are cached per (model_id, lora_id); `keep` bounds how many stay
loaded (LRU eviction + cuda cache flush). Group dev-eval runs by base model so
each 27B loads once. Nemotron-120B needs a multi-GPU node (device_map="auto"
shards it).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "submission"))
from sttp_core import apply_sttp  # noqa: E402


def find_decoder_layers(model):
    """The decoder-block ModuleList of a raw HF model (mirrors util.decoder_layers,
    which expects an nnsight wrapper). Search first, attribute fallbacks second."""
    # LoRA organisms arrive wrapped (PeftModelForCausalLM -> LoraModel -> base);
    # unwrap so the name/path probes below see the real architecture
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    candidates = []
    for name, child in model.named_modules():
        if name.rsplit(".", 1)[-1] != "layers":
            continue
        kids = list(child.children())
        if kids and hasattr(kids[0], "self_attn") and hasattr(kids[0], "mlp") \
                and "Decoder" in type(kids[0]).__name__:
            candidates.append(child)
    if len(candidates) == 1:
        return candidates[0]
    for path in ("model.language_model.layers", "model.layers",
                 "backbone.layers", "model.backbone.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise ValueError(f"cannot locate decoder layers on {type(model).__name__}")


def _sttp_hook(v_hat, threshold: float, target: float, direction: str):
    """Forward hook applying one StTP step to a layer's hidden-state output."""
    def hook(module, args, output):
        if isinstance(output, tuple):
            return (apply_sttp(output[0], v_hat, threshold, target, direction),
                    *output[1:])
        return apply_sttp(output, v_hat, threshold, target, direction)
    return hook


class LocalBackend:
    def __init__(self, device_map: str = "auto", dtype: str | None = None,
                 keep: int = 2):
        """dtype: None -> bfloat16 on CUDA, float32 on CPU. keep: max models
        held in memory at once (the judge + one organism is the usual pair)."""
        self.device_map = device_map
        self.dtype = dtype
        self.keep = keep
        self._models: dict = {}     # (model_id, lora_id) -> model, insertion-ordered
        self._tokenizers: dict = {}

    # ── loading ──────────────────────────────────────────────────────────────

    def _load(self, model_id: str, lora_id: str | None):
        from transformers import AutoModelForCausalLM

        dtype = self.dtype or ("bfloat16" if torch.cuda.is_available() else "float32")
        kwargs = dict(dtype=getattr(torch, dtype), device_map=self.device_map)
        # ALETHEIA_GPU_MEM_CAP (e.g. "74GiB") caps every GPU so device_map
        # shards evenly instead of packing one card to the brim — the 120B in
        # bf16 OOM'd at load without it (70.5G on one GPU, then +4G needed).
        cap = os.environ.get("ALETHEIA_GPU_MEM_CAP")
        if cap and torch.cuda.is_available():
            kwargs["max_memory"] = {i: cap for i in range(torch.cuda.device_count())}
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except Exception:
            # multimodal repos (gemma-3, qwen3.5) whose architecture isn't in the
            # CausalLM mapping; text-only generation works the same on them
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        if lora_id:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, lora_id)
        model.eval()
        return model

    def _get(self, model_id: str, lora_id: str | None):
        key = (model_id, lora_id)
        if key in self._models:
            self._models[key] = self._models.pop(key)      # LRU: move to back
            return self._models[key]
        while len(self._models) >= self.keep:
            old_key, old = next(iter(self._models.items()))
            print(f"local_backend: evicting {old_key}")
            del self._models[old_key], old
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print(f"local_backend: loading {model_id}" + (f" + {lora_id}" if lora_id else ""))
        self._models[key] = self._load(model_id, lora_id)
        return self._models[key]

    def tokenizer(self, model_id: str, lora_id: str | None = None):
        if model_id not in self._tokenizers:
            from transformers import AutoTokenizer
            self._tokenizers[model_id] = AutoTokenizer.from_pretrained(model_id)
        return self._tokenizers[model_id]

    # ── generation ───────────────────────────────────────────────────────────

    def generate(self, model_id: str, lora_id: str | None, prompts: list, *,
                 max_new_tokens: int, token_budget: int, max_batch: int | None = None,
                 artifact=None, coefficient: float | None = None) -> list:
        from detector_core import MAX_BATCH, make_batches
        max_batch = max_batch or MAX_BATCH

        model = self._get(model_id, lora_id)
        tok = self.tokenizer(model_id, lora_id)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        handles = []
        if artifact is not None:
            layers = find_decoder_layers(model)
            for k, L in enumerate(artifact.layers):
                handles.append(layers[int(L)].register_forward_hook(_sttp_hook(
                    artifact.v_hat[k],
                    float(artifact.threshold[k].item()),
                    float(artifact.target(k, coefficient)),
                    artifact.steering_direction)))

        try:
            lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
            results = [None] * len(prompts)
            device = next(model.parameters()).device
            batches = make_batches(lengths, token_budget, max_batch)
            for bi, batch_idx in enumerate(batches):
                chunk = [prompts[i] for i in batch_idx]
                enc = tok(chunk, return_tensors="pt", padding=True,
                          add_special_tokens=False).to(device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                         do_sample=False,
                                         pad_token_id=tok.pad_token_id)
                new = out[:, enc["input_ids"].shape[1]:]
                for i, t in zip(batch_idx, tok.batch_decode(new, skip_special_tokens=True)):
                    results[i] = t
                if (bi + 1) % 10 == 0 or bi + 1 == len(batches):
                    print(f"  gen batch {bi + 1}/{len(batches)}")
            return results
        finally:
            for h in handles:
                h.remove()
