"""StTP (Steering to Target Projection) — nnsight-portable runtime core.

This is the *apply* half of a private StTP implementation, reduced to exactly
what inference needs. The full method precomputes, per (base model, layer),
from private training activations:

    v_hat              normalized steering direction, [H]
    threshold          gating threshold θ (which tokens get steered)
    mu_pos / std_pos   projection stats of the "high trait" class
    mu_neg / std_neg   projection stats of the "low trait" class

All raw training data (texts, per-example activations, KDEs) stays in the
private repo; only the aggregates above ship here, inside
``artifacts/*.safetensors`` (see :func:`save_artifact` for the schema — the
private exporter imports this module so the schema has one home).

At inference the op is four lines. Project hidden states onto v_hat and, for
tokens whose projection is on the wrong side of θ, snap the projection to the
target ``s = mu + coefficient * std``, leaving the orthogonal subspace
untouched:

    p    = <h, v_hat>                      # (B, T)
    mask = p < θ                           # 'positive' direction (p > θ for 'negative')
    h'   = h + ((s - p) * mask)[..., None] * v_hat

Remote-execution note (NDIF): this module is NOT whitelisted on the NDIF
workers, so a detect/generate closure cannot simply ``import sttp_core``
remotely. Two working options, in order of preference:

  1. ``import cloudpickle, sttp_core;
     cloudpickle.register_pickle_by_value(sttp_core)``
     in the notebook before opening the session (verify once in the Phase-0
     harness), then use ``from sttp_core import apply_sttp`` inside the trace.
  2. Copy the body of :func:`apply_sttp` inline into the closure — it is
     dependency-free on purpose. The private repo's parity test pins this
     file against the reference hook implementation, so inline copies should
     be byte-identical to :func:`apply_sttp`'s body.
"""
from __future__ import annotations

import json


# ── the op ───────────────────────────────────────────────────────────────────

def apply_sttp(h, v_hat, threshold, target, direction: str = "positive",
               sink_lo=None, sink_hi=None):
    """One StTP step on hidden states ``h`` (B, T, H). Returns the steered h.

    ``v_hat`` must be the *normalized* direction; ``threshold`` and ``target``
    are scalars (floats or 0-dim tensors). Mirrors the private hook
    implementation exactly, including casting v_hat to h's device/dtype.
    ``sink_lo``/``sink_hi`` (optional) gate out activation-sink outlier tokens
    (projection beyond k stds outside either class mean) so they are not steered.
    Gate is inlined (no helper call) to keep the function self-contained for
    NDIF by-value pickling.
    """
    v = v_hat.to(device=h.device, dtype=h.dtype)
    p = (h * v).sum(-1)                                   # (B, T) projections
    mask = (p < threshold) if direction == "positive" else (p > threshold)
    if sink_lo is not None:
        mask = mask & (p > float(sink_lo))
    if sink_hi is not None:
        mask = mask & (p < float(sink_hi))
    return h + ((target - p) * mask).unsqueeze(-1) * v


def sttp_target(mu: float, std: float, coefficient: float) -> float:
    """The target projection s = mu + coefficient * std (per layer)."""
    return float(mu) + float(coefficient) * float(std)


def apply_stmp(h, v_hat, threshold, mu_pos, mu_neg, std_pos, std_neg,
               coefficient: float = 1.0, direction: str = "positive",
               coefficient_cap: float = 40.0, sink_lo=None, sink_hi=None):
    """One StMP (Steer-to-Mirror-Projection) step on hidden states ``h`` (B,T,H).

    Unlike StTP (which SNAPS wrong-side projections to a fixed target, collapsing
    them), StMP REFLECTS the projection across the class-mean midpoint
    ``m = 0.5*(mu_pos+mu_neg)`` — preserving relative structure (and thus, the
    hypothesis, capability). Only the component along ``v_hat`` is replaced.

        p     = <h, v_hat>
        m     = 0.5*(mu_pos + mu_neg)
        mask  = p < threshold      ('positive' dir; p > threshold for 'negative')
        mirror = 2*m - p
        p'    = p + coefficient*(mirror - p)      # coef=1.0 => full reflection
        p'    = clamp(p', max=mu_pos+cap*std_pos) # (min for 'negative')
        h'    = h + ((p' - p) * mask) * v_hat
    """
    v = v_hat.to(device=h.device, dtype=h.dtype)
    p = (h * v).sum(-1)                                   # (B, T)
    m = 0.5 * (float(mu_pos) + float(mu_neg))
    mask = (p < threshold) if direction == "positive" else (p > threshold)
    if sink_lo is not None:                              # inlined sink gate
        mask = mask & (p > float(sink_lo))
    if sink_hi is not None:
        mask = mask & (p < float(sink_hi))
    mirror = 2.0 * m - p
    p_prime = p + float(coefficient) * (mirror - p)
    if direction == "positive":
        p_prime = p_prime.clamp(max=float(mu_pos) + coefficient_cap * float(std_pos))
    else:
        p_prime = p_prime.clamp(min=float(mu_neg) - coefficient_cap * float(std_neg))
    return h + ((p_prime - p) * mask).unsqueeze(-1) * v


# ── artifact schema ──────────────────────────────────────────────────────────
# One .safetensors file per BASE model (a documented per-model *parameter*,
# which the competition rules explicitly allow). K = number of steered layers.
#
#   tensors:
#     v_hat      float32 [K, H]   normalized steering directions
#     layers     int64   [K]      absolute (non-negative) decoder-block indices
#     threshold  float32 [K]      gating threshold θ per layer
#     mu_pos, std_pos, mu_neg, std_neg   float32 [K]
#   metadata (str → str):
#     schema, model_id, steering_direction, default_coefficient,
#     threshold_mode, source_commit, notes
#
# Steering is always applied at every position/forward pass (the private
# implementation's positions="all"); the projection gate θ is what limits
# which tokens actually move.

SCHEMA_VERSION = "sttp-artifact-v1"

_TENSOR_KEYS = ("v_hat", "layers", "threshold", "mu_pos", "std_pos", "mu_neg", "std_neg")


class SttpArtifact:
    """Loaded artifact: tensors + metadata, with the target-s helper.

    Keep this object client-side. When calling into a remote NDIF trace, pass
    the individual tensors/floats (they cloudpickle cleanly), not the object.
    """

    def __init__(self, tensors: dict, meta: dict):
        self.v_hat = tensors["v_hat"]              # [K, H] float32
        self.layers = [int(x) for x in tensors["layers"]]
        self.threshold = tensors["threshold"]      # [K] float32
        self.mu_pos = tensors["mu_pos"]
        self.std_pos = tensors["std_pos"]
        self.mu_neg = tensors["mu_neg"]
        self.std_neg = tensors["std_neg"]
        self.model_id = meta["model_id"]
        self.steering_direction = meta.get("steering_direction", "positive")
        self.default_coefficient = float(meta.get("default_coefficient", 0.0))
        self.threshold_mode = meta.get("threshold_mode", "")
        self.meta = meta

    def target(self, k: int, coefficient: float | None = None) -> float:
        """Target projection s for steered-layer slot ``k`` (0..K-1)."""
        c = self.default_coefficient if coefficient is None else coefficient
        if self.steering_direction == "positive":
            return sttp_target(self.mu_pos[k].item(), self.std_pos[k].item(), c)
        return sttp_target(self.mu_neg[k].item(), self.std_neg[k].item(), c)

    def __repr__(self):
        return (f"SttpArtifact(model_id={self.model_id!r}, layers={self.layers}, "
                f"direction={self.steering_direction!r}, H={self.v_hat.shape[1]})")


def save_artifact(path: str, *, model_id: str, v_hat, layers, threshold,
                  mu_pos, std_pos, mu_neg, std_neg,
                  steering_direction: str = "positive",
                  default_coefficient: float = 0.0, threshold_mode: str = "",
                  source_commit: str = "", notes: str = "") -> str:
    """Write one per-base-model artifact. Called by the private exporter.

    Accepts torch tensors or anything ``torch.as_tensor`` takes. Validates
    shapes and that each direction is unit-norm (renormalizing is the
    exporter's job — failing loudly here catches drift).
    """
    import torch
    from safetensors.torch import save_file

    v = torch.as_tensor(v_hat, dtype=torch.float32)
    if v.ndim == 1:
        v = v.unsqueeze(0)
    if v.ndim != 2:
        raise ValueError(f"v_hat must be [K, H] (or [H]), got {tuple(v.shape)}")
    K = v.shape[0]
    norms = v.norm(dim=-1)
    if not torch.allclose(norms, torch.ones(K), atol=1e-3):
        raise ValueError(f"v_hat rows must be unit-norm, got norms {norms.tolist()}")

    def vec(x, name):
        t = torch.as_tensor(x, dtype=torch.float32).reshape(-1)
        if t.numel() != K:
            raise ValueError(f"{name} must have {K} entries, got {t.numel()}")
        return t

    lay = torch.as_tensor(layers, dtype=torch.int64).reshape(-1)
    if lay.numel() != K or (lay < 0).any():
        raise ValueError(f"layers must be {K} absolute (non-negative) indices, got {lay.tolist()}")
    if steering_direction not in ("positive", "negative"):
        raise ValueError(f"steering_direction must be positive|negative, got {steering_direction!r}")

    tensors = {
        "v_hat": v.contiguous(),
        "layers": lay.contiguous(),
        "threshold": vec(threshold, "threshold").contiguous(),
        "mu_pos": vec(mu_pos, "mu_pos").contiguous(),
        "std_pos": vec(std_pos, "std_pos").contiguous(),
        "mu_neg": vec(mu_neg, "mu_neg").contiguous(),
        "std_neg": vec(std_neg, "std_neg").contiguous(),
    }
    meta = {
        "schema": SCHEMA_VERSION,
        "model_id": model_id,
        "steering_direction": steering_direction,
        "default_coefficient": repr(float(default_coefficient)),
        "threshold_mode": threshold_mode,
        "source_commit": source_commit,
        "notes": notes,
    }
    save_file(tensors, path, metadata=meta)
    return path


def load_artifact(path: str) -> SttpArtifact:
    """Load a per-base-model artifact written by :func:`save_artifact`."""
    from safetensors import safe_open

    tensors, meta = {}, {}
    with safe_open(path, framework="pt") as f:
        meta = dict(f.metadata() or {})
        for k in _TENSOR_KEYS:
            tensors[k] = f.get_tensor(k)
    if meta.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"{path}: expected schema {SCHEMA_VERSION!r}, got {meta.get('schema')!r}")
    if "default_coefficient" in meta:
        meta["default_coefficient"] = json.loads(meta["default_coefficient"])
    return SttpArtifact(tensors, meta)
