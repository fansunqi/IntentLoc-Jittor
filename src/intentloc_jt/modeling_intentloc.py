"""IntentLoc: intent-level object detection on top of Qwen2.5-VL (Jittor).

Jittor port of ``intentloc/modeling_intentloc.py``. Paper terminology (Section 4):

* Dual visual feature fusion, Eq. (1)        -> :class:`DualVisualFusion`
* Visual memory encoder                      -> :class:`VisualMemoryEncoder`
* Crosshair Attention decoder, Eq. (2)-(5)   -> :class:`CrosshairAttentionDecoder`
* Layer-wise crosshair supervision, Eq. (7)  -> :func:`crosshair_loss`
* Direct Cross-Attention Readout, Eq. (8)    -> :class:`DirectCrossAttentionReadout`
* Patch loss, Eq. (9)                        -> :func:`patch_kl_loss`

The semantic query q^(0) is the last-layer VLM hidden state of the placeholder
token; the raw visual tokens are the vision-encoder outputs and the
contextualized visual tokens are their last-layer VLM hidden states.

Numerics follow PyTorch op by op: in bf16, every element-wise op is computed
in fp32 and rounded to bf16 once (``_r``), reductions / softmax / LayerNorm
accumulate in fp32 (see :mod:`intentloc_jt.ops`).
"""

import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import jittor as jt
import numpy as np
from jittor import nn

from intentloc_jt import ops
from intentloc_jt.checkpoint import Config, copy_tokenizer_files, iter_checkpoint, rename_key, round_to_bf16, \
    save_sharded
from intentloc_jt.ops import LayerNorm, Linear
from intentloc_jt.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from intentloc_jt.utils import rank0_print

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# canonical name -> (name used by pre-release checkpoints, default)
_CONFIG_FIELDS = {
    "intentloc_num_layers": ("groundingdino_num_layers", 3),
    "intentloc_num_heads": ("groundingdino_num_attention_heads", 8),
    "intentloc_dropout": ("groundingdino_dropout", 0.1),
    "intentloc_ffn_dim": ("groundingdino_ffn_dim", None),
    "use_dual_visual_fusion": ("use_dual_visual", True),
    "use_crosshair": ("use_spatial_query", True),
    "crosshair_loss_weight": ("spatial_ref_loss_weight", 0.1),
    "target_distribution": (None, "uniform"),
    "gaussian_sigma": (None, 1.5),
    "placeholder_token_id": ("pointer_pad_token_id", None),
    "placeholder_start_token_id": ("pointer_start_token_id", None),
    "placeholder_end_token_id": ("pointer_end_token_id", None),
}
_LEGACY_ONLY_CONFIG_FIELDS = (
    "groundingdino_projection_dim",
    "patch_distribution_head",
    "detach_visual_ctx",
)


def resolve_intentloc_config(config) -> None:
    """Fill IntentLoc fields in-place, translating pre-release field names."""
    for name, (legacy_name, default) in _CONFIG_FIELDS.items():
        value = getattr(config, name, None)
        legacy_value = getattr(config, legacy_name, None) if legacy_name else None
        if value is None:
            value = legacy_value if legacy_value is not None else default
        setattr(config, name, value)
        if legacy_name and hasattr(config, legacy_name):
            delattr(config, legacy_name)
    for legacy_name in _LEGACY_ONLY_CONFIG_FIELDS:
        if hasattr(config, legacy_name):
            delattr(config, legacy_name)


# Regex renames applied by `from_pretrained` so that pre-release checkpoints
# (head stored as `multi_patch_pointer_head.*`) load into this implementation.
_LEGACY = r"^multi_patch_pointer_head\."
LEGACY_KEY_MAPPING: Dict[str, str] = {
    _LEGACY + r"visual_gate$": "intentloc_head.fusion_gate.gate_logit",
    _LEGACY + r"output_head_logits$": "intentloc_head.readout.head_mixing_logits",
    _LEGACY + r"enc_attn\.(\d+)\.": r"intentloc_head.encoder.layers.\1.self_attn.",
    _LEGACY + r"enc_attn_norm\.(\d+)\.": r"intentloc_head.encoder.layers.\1.attn_norm.",
    _LEGACY + r"enc_ffn\.(\d+)\.0\.": r"intentloc_head.encoder.layers.\1.ffn.fc1.",
    _LEGACY + r"enc_ffn\.(\d+)\.3\.": r"intentloc_head.encoder.layers.\1.ffn.fc2.",
    _LEGACY + r"enc_ffn_norm\.(\d+)\.": r"intentloc_head.encoder.layers.\1.ffn_norm.",
    _LEGACY + r"enc_final_norm\.": "intentloc_head.encoder.final_norm.",
    _LEGACY + r"dec_attn\.(\d+)\.": r"intentloc_head.decoder.layers.\1.cross_attn.",
    _LEGACY + r"dec_attn_norm\.(\d+)\.": r"intentloc_head.decoder.layers.\1.attn_norm.",
    _LEGACY + r"dec_ffn\.(\d+)\.0\.": r"intentloc_head.decoder.layers.\1.ffn.fc1.",
    _LEGACY + r"dec_ffn\.(\d+)\.3\.": r"intentloc_head.decoder.layers.\1.ffn.fc2.",
    _LEGACY + r"dec_ffn_norm\.(\d+)\.": r"intentloc_head.decoder.layers.\1.ffn_norm.",
    _LEGACY + r"dec_final_norm\.": "intentloc_head.unused_legacy.dec_final_norm.",
    _LEGACY + r"ref_head\.(\d+)\.0\.": r"intentloc_head.decoder.layers.\1.crosshair.fc1.",
    _LEGACY + r"ref_head\.(\d+)\.2\.": r"intentloc_head.decoder.layers.\1.crosshair.fc2.",
    _LEGACY + r"spatial_scale\.(\d+)$": r"intentloc_head.decoder.layers.\1.crosshair.spatial_scale",
}

# Parameters of pre-release checkpoints that have no counterpart (see LEGACY_KEY_MAPPING).
KEYS_TO_IGNORE_ON_LOAD_UNEXPECTED = [
    r"^intentloc_head\.unused_legacy\.",
    r"^intentloc_head\.decoder\.layers\.\d+\.(ffn|ffn_norm|cross_attn\.out_proj)\.",
]


# Parameters that are 0-dim tensors in the PyTorch implementation.
SCALAR_PARAM_SUFFIXES = ("fusion_gate.gate_logit", "crosshair.spatial_scale")


def _r(x: jt.Var, dtype) -> jt.Var:
    """Round an fp32 intermediate to ``dtype`` (one PyTorch element-wise op)."""
    return ops.to_dtype(x, dtype)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class MultiheadAttention(nn.Module):
    """Multi-head attention with the parameter layout of ``nn.MultiheadAttention``.

    ``out_proj`` can be omitted for the last decoder layer, whose attention
    logits are read out directly by DCAR and whose output is never used.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float, with_output: bool = True, dtype="float32"):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model={d_model} is not divisible by num_heads={num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.in_proj_weight = jt.zeros((3 * d_model, d_model), dtype=dtype)
        self.in_proj_bias = jt.zeros((3 * d_model,), dtype=dtype)
        self.out_proj = Linear(d_model, d_model, dtype=dtype) if with_output else None

    def _split_heads(self, x: jt.Var) -> jt.Var:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

    def project(self, query: jt.Var, memory: Optional[jt.Var] = None):
        """Return per-head Q, K, V. ``memory=None`` means self-attention."""
        d = self.d_model
        w, b = self.in_proj_weight, self.in_proj_bias
        if memory is None:
            qkv = ops.linear(query, w, b)
            q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
        else:
            q = ops.linear(query, w[:d], b[:d])
            k = ops.linear(memory, w[d:2 * d], b[d:2 * d])
            v = ops.linear(memory, w[2 * d:], b[2 * d:])
        return self._split_heads(q), self._split_heads(k), self._split_heads(v)

    def execute(self, query, memory=None, key_padding_mask=None, attn_bias=None):
        """query ``[B, L, D]``; memory ``[B, S, D]``; key_padding_mask ``[B, S]`` (True = pad);
        attn_bias ``[B, L, S]`` additive bias shared across heads."""
        q, k, v = self.project(query, memory)
        batch, _, q_len, _ = q.shape
        if attn_bias is not None:
            attn_bias = ops.to_dtype(attn_bias, q.dtype)  # SDPA receives a mask in the query dtype
        out = ops.attention(q, k, v, key_padding_mask=key_padding_mask, attn_bias=attn_bias,
                            dropout_p=self.dropout, training=self.is_training())
        out = out.transpose(0, 2, 1, 3).reshape(batch, q_len, self.d_model)
        return self.out_proj(out)

    def attention_logits(self, query, memory, key_padding_mask=None, attn_bias=None):
        """Pre-softmax attention logits a^{(l,k)}_j of Eq. (3), shape ``[B, K, L, S]``."""
        q, k, _ = self.project(query, memory)
        dt = q.dtype
        logits = ops.matmul(q, k.transpose(0, 1, 3, 2))
        logits = _r(ops.f32(logits) * (self.head_dim ** -0.5), dt)
        if attn_bias is not None:
            logits = _r(ops.f32(logits) + ops.f32(ops.to_dtype(attn_bias, dt)).unsqueeze(1), dt)
        if key_padding_mask is not None:
            fill = jt.array(np.float32(ops.finfo_min(dt))).cast(dt)
            logits = jt.where(key_padding_mask[:, None, None, :], fill, logits)
        return logits


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float, dtype="float32"):
        super().__init__()
        self.fc1 = Linear(d_model, ffn_dim, dtype=dtype)
        self.fc2 = Linear(ffn_dim, d_model, dtype=dtype)
        self.dropout = dropout

    def execute(self, x):
        return self.fc2(ops.dropout(ops.gelu(self.fc1(x)), self.dropout, self.is_training()))


class DualVisualFusion(nn.Module):
    """Eq. (1): e~_j = rho * e_j + (1 - rho) * h^v_j with rho = sigmoid(gate_logit)."""

    def __init__(self, dtype="float32"):
        super().__init__()
        self.gate_logit = jt.zeros([], dtype=dtype)  # rho = 0.5 at init

    @property
    def rho(self) -> jt.Var:
        return ops.sigmoid(self.gate_logit)

    def execute(self, raw_visual, contextual_visual):
        dt = raw_visual.dtype
        rho = ops.f32(self.rho)
        a = _r(rho * ops.f32(raw_visual), dt)
        b = _r(_r(1.0 - rho, dt).float32() * ops.f32(contextual_visual), dt)
        return _r(ops.f32(a) + ops.f32(b), dt)


class EncoderLayer(nn.Module):
    """Pre-norm self-attention + FFN over the fused visual tokens."""

    def __init__(self, d_model, num_heads, ffn_dim, dropout, dtype="float32"):
        super().__init__()
        self.attn_norm = LayerNorm(d_model, dtype=dtype)
        self.self_attn = MultiheadAttention(d_model, num_heads, dropout, dtype=dtype)
        self.ffn_norm = LayerNorm(d_model, dtype=dtype)
        self.ffn = FeedForward(d_model, ffn_dim, dropout, dtype=dtype)
        self.dropout = dropout

    def execute(self, x, padding_mask):
        train = self.is_training()
        x = x + ops.dropout(self.self_attn(self.attn_norm(x), key_padding_mask=padding_mask), self.dropout, train)
        x = x + ops.dropout(self.ffn(self.ffn_norm(x)), self.dropout, train)
        return x


class VisualMemoryEncoder(nn.Module):
    """Transforms fused visual tokens into the visual memory Z = {z_j}."""

    def __init__(self, d_model, num_layers, num_heads, ffn_dim, dropout, dtype="float32"):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, ffn_dim, dropout, dtype)
                                     for _ in range(num_layers)])
        self.final_norm = LayerNorm(d_model, dtype=dtype)

    def execute(self, x, padding_mask):
        for layer in self.layers:
            x = layer(x, padding_mask)
        return self.final_norm(x)


class Crosshair(nn.Module):
    """Eq. (2)-(3): crosshair r^(l) = sigmoid(f_l(LN(q))) and its Gaussian spatial prior.

    The final layer of f_l is zero-initialized so every crosshair starts at the
    screen center. The spread is s_l = softplus(spatial_scale) + 0.3 (~1.0 at init).
    """

    def __init__(self, d_model, dtype="float32"):
        super().__init__()
        self.fc1 = Linear(d_model, d_model, dtype=dtype)
        self.fc2 = Linear(d_model, 2, dtype=dtype)
        self.spatial_scale = jt.zeros([], dtype=dtype)

    def execute(self, normed_query):
        """Return crosshairs ``[B, Q, 2]`` as normalized (x, y)."""
        return ops.sigmoid(self.fc2(ops.gelu(self.fc1(normed_query))))

    def spatial_prior(self, crosshair, patch_centers):
        """-||c_j - r||^2 / (2 s^2), shape ``[B, Q, N]`` (``patch_centers``: ``[B, N, 2]``)."""
        dt = crosshair.dtype
        f = ops.f32
        dx = _r(f(patch_centers[..., 0]).unsqueeze(1) - f(crosshair[..., 0:1]), dt)
        dy = _r(f(patch_centers[..., 1]).unsqueeze(1) - f(crosshair[..., 1:2]), dt)
        sigma = _r(f(ops.softplus(self.spatial_scale)) + 0.3, dt)
        denom = _r(f(_r(2.0 * f(sigma), dt)) * f(sigma), dt)
        sq = _r(f(_r(f(dx) * f(dx), dt)) + f(_r(f(dy) * f(dy), dt)), dt)
        return _r(-f(sq) / f(denom), dt)


class DecoderLayer(nn.Module):
    """One Crosshair Attention decoder layer.

    Non-final layers update the query with cross-attention and an FFN, Eq. (5).
    The final layer only produces the attention logits consumed by DCAR.
    """

    def __init__(self, d_model, num_heads, ffn_dim, dropout, use_crosshair, is_last, dtype="float32"):
        super().__init__()
        self.is_last = is_last
        self.dropout = dropout
        self.attn_norm = LayerNorm(d_model, dtype=dtype)
        self.crosshair = Crosshair(d_model, dtype) if use_crosshair else None
        self.cross_attn = MultiheadAttention(d_model, num_heads, dropout, with_output=not is_last, dtype=dtype)
        if not is_last:
            self.ffn_norm = LayerNorm(d_model, dtype=dtype)
            self.ffn = FeedForward(d_model, ffn_dim, dropout, dtype=dtype)

    def execute(self, query, memory, patch_centers, memory_padding_mask):
        """Return (updated query, or final-layer logits ``[B, K, Q, N]``; crosshair or None)."""
        normed = self.attn_norm(query)
        crosshair, bias = None, None
        if self.crosshair is not None:
            crosshair = self.crosshair(normed)
            bias = self.crosshair.spatial_prior(crosshair, patch_centers)
        if self.is_last:
            return self.cross_attn.attention_logits(normed, memory, memory_padding_mask, bias), crosshair
        train = self.is_training()
        query = query + ops.dropout(self.cross_attn(normed, memory, memory_padding_mask, bias), self.dropout, train)
        query = query + ops.dropout(self.ffn(self.ffn_norm(query)), self.dropout, train)
        return query, crosshair


class CrosshairAttentionDecoder(nn.Module):
    def __init__(self, d_model, num_layers, num_heads, ffn_dim, dropout, use_crosshair, dtype="float32"):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, ffn_dim, dropout, use_crosshair, is_last=(i == num_layers - 1),
                         dtype=dtype)
            for i in range(num_layers)
        ])

    def execute(self, query, memory, patch_centers, memory_padding_mask):
        """Return final-layer attention logits ``[B, K, Q, N]`` and the per-layer crosshairs."""
        crosshairs = []
        for layer in self.layers:
            query, crosshair = layer(query, memory, patch_centers, memory_padding_mask)
            if crosshair is not None:
                crosshairs.append(crosshair)
        return query, crosshairs


class DirectCrossAttentionReadout(nn.Module):
    """Eq. (8): y^_j = softmax_j( sum_k softmax(omega)_k * a^{(L,k)}_j )."""

    def __init__(self, num_heads, dtype="float32"):
        super().__init__()
        self.head_mixing_logits = jt.zeros((num_heads,), dtype=dtype)  # omega, uniform at init

    @property
    def head_weights(self) -> jt.Var:
        return ops.softmax(self.head_mixing_logits, dim=0)

    def execute(self, final_logits, memory_padding_mask):
        """Mix ``[B, K, Q, N]`` head logits into patch logits ``[B, Q, N]``."""
        dt = final_logits.dtype
        w = ops.f32(ops.to_dtype(self.head_weights, dt)).reshape(1, -1, 1, 1)
        patch_logits = _r((w * ops.f32(final_logits)).sum(dim=1), dt)  # einsum, fp32 accumulation
        if memory_padding_mask is not None:
            fill = jt.array(np.float32(ops.finfo_min(dt))).cast(dt)
            patch_logits = jt.where(memory_padding_mask.unsqueeze(1), fill, patch_logits)
        return patch_logits


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def target_patch_distribution(patch_labels: jt.Var) -> Tuple[jt.Var, jt.Var]:
    """Eq. (6): uniform mass over the patches intersecting the ground-truth box."""
    labels = ops.f32(patch_labels)
    mass = labels.sum(dim=-1, keepdims=True)
    return labels / (mass + 1e-8), mass.squeeze(-1)


def gaussian_patch_distribution(points: jt.Var, patch_centers: jt.Var,
                                grid_sizes: List[Tuple[int, int]], sigma: float) -> jt.Var:
    """Isotropic Gaussian target centered on each annotated point.

    Used by IntentLoc-Embodied in place of the uniform target of Eq. (6).
    The distance is measured in patch units, so ``sigma`` is a number of
    patches and is independent of the image resolution.

    Args:
        points: ``[B, Q, 2]`` normalized (x, y) targets.
        patch_centers: ``[B, N, 2]`` normalized patch centers.
        grid_sizes: per-sample ``(n_height, n_width)``.
    Returns:
        ``[B, Q, N]`` distribution, normalized over patches (fp32).
    """
    dt = points.dtype
    batch = points.shape[0]
    scale = ops.to_dtype(  # [B, 1, 2], (width, height) in patches
        jt.array(np.asarray([[grid_sizes[i][1], grid_sizes[i][0]] for i in range(batch)], dtype=np.float32)),
        dt).unsqueeze(1)
    f = ops.f32
    dx = _r(f(_r(f(patch_centers[..., 0]).unsqueeze(1) - f(points[..., 0:1]), dt)) * f(scale[..., 0:1]), dt)
    dy = _r(f(_r(f(patch_centers[..., 1]).unsqueeze(1) - f(points[..., 1:2]), dt)) * f(scale[..., 1:2]), dt)
    sq = _r(f(_r(f(dx) * f(dx), dt)) + f(_r(f(dy) * f(dy), dt)), dt)
    logits = _r(-f(sq) / np.float32(2.0 * max(sigma, 1e-3) ** 2), dt)
    return ops.softmax(logits, dim=-1, out_dtype="float32")


def patch_kl_loss(patch_logits, target, memory_padding_mask, query_padding_mask, sample_mask):
    """L_patch = KL(y || y^), averaged over queries and then over samples."""
    log_probs = ops.log_softmax(patch_logits, dim=-1)
    zero = jt.array(np.float32(0.0)).cast(log_probs.dtype)
    if memory_padding_mask is not None:
        log_probs = jt.where(memory_padding_mask.unsqueeze(1), zero, log_probs)
    if query_padding_mask is not None:
        log_probs = jt.where(query_padding_mask.unsqueeze(-1), zero, log_probs)
    # F.kl_div(input, target, reduction="none") = xlogy(target, target) - target * input  (fp32)
    safe_t = jt.where(target > 0, target, jt.ones_like(target))
    kl = jt.where(target > 0, target * jt.log(safe_t), jt.zeros_like(target)) - target * ops.f32(log_probs)
    if memory_padding_mask is not None:
        kl = jt.where(memory_padding_mask.unsqueeze(1), jt.zeros_like(kl), kl)
    if query_padding_mask is not None:
        kl = jt.where(query_padding_mask.unsqueeze(-1), jt.zeros_like(kl), kl)
        n_queries = jt.maximum((1 - query_padding_mask.float32()).sum(dim=-1), 1.0)
    else:
        n_queries = jt.full((kl.shape[0],), float(kl.shape[1]))
    per_sample = kl.sum(dims=(-2, -1)) / n_queries
    if sample_mask is not None:
        per_sample = per_sample * ops.f32(sample_mask)
    return per_sample.mean()


def _smooth_l1(x, y, beta=1.0):
    d = (x - y).abs()
    return jt.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta)


def crosshair_loss(crosshairs, target, target_mass, patch_centers, query_padding_mask, sample_mask,
                   valid_np: Optional[np.ndarray] = None):
    """Eq. (7): supervise every crosshair with the center r* of the target distribution.

    Implemented with Smooth-L1 (beta=1); since all coordinates lie in [0, 1]
    this is 0.5 * squared error per coordinate.
    ``valid_np`` (optional) is the host-side validity mask, to avoid a device sync.
    """
    gt = jt.matmul(target, ops.f32(patch_centers))  # r* = sum_j y_j c_j, [B, Q, 2]
    if valid_np is None:
        valid = target_mass.numpy() > 0
        if query_padding_mask is not None:
            valid &= ~query_padding_mask.numpy()
        if sample_mask is not None:
            valid &= ops.f32(sample_mask).numpy().astype(bool)[:, None]
    else:
        valid = valid_np
    if not valid.any():
        # Differentiable zero for batches without any valid target.
        return sum(ops.f32(c).sum() for c in crosshairs) * 0.0
    w = jt.array(valid.astype(np.float32))
    n_valid = float(valid.sum())
    per_layer = [(_smooth_l1(ops.f32(c), gt).mean(dim=-1) * w).sum() / n_valid for c in crosshairs]
    return jt.stack(per_layer).mean()


# ---------------------------------------------------------------------------
# IntentLoc head
# ---------------------------------------------------------------------------

@dataclass
class IntentLocHeadOutput:
    patch_probs: jt.Var                       # [B, Q, N] predicted patch distribution y^
    patch_logits: jt.Var                      # [B, Q, N]
    crosshairs: List[jt.Var]                  # L x [B, Q, 2]
    patch_loss: Optional[jt.Var] = None
    crosshair_loss: Optional[jt.Var] = None


def patch_centers_for_grid(n_height: int, n_width: int, dtype="float32") -> np.ndarray:
    """Normalized (x, y) centers c_j of an ``n_height x n_width`` patch grid, ``[N, 2]`` (numpy fp32).

    Computed in the visual-feature dtype (each op rounded to bf16 for bf16 models), matching training.
    """
    rnd = round_to_bf16 if ops.dtype_name(dtype) == "bfloat16" else (lambda a: a.astype(np.float32))
    rows = rnd(rnd(np.arange(n_height, dtype=np.float32)) + np.float32(0.5))
    cols = rnd(rnd(np.arange(n_width, dtype=np.float32)) + np.float32(0.5))
    grid_y, grid_x = np.meshgrid(rows, cols, indexing="ij")
    gx = rnd(grid_x / np.float32(n_width)).reshape(-1)
    gy = rnd(grid_y / np.float32(n_height)).reshape(-1)
    return np.stack((gx, gy), axis=-1).astype(np.float32)


class IntentLocHead(nn.Module):
    """Encoder-decoder localization head: fusion -> encoder -> Crosshair decoder -> DCAR."""

    def __init__(self, d_model, num_layers=3, num_heads=8, ffn_dim=None, dropout=0.1,
                 use_dual_visual_fusion=True, use_crosshair=True, target_distribution="uniform",
                 gaussian_sigma=1.5, dtype="float32", init_std=0.02, seed=None):
        super().__init__()
        ffn_dim = ffn_dim or d_model
        self.num_layers = num_layers
        self.use_crosshair = use_crosshair
        if target_distribution not in {"uniform", "gaussian"}:
            raise ValueError(
                f"target_distribution must be uniform or gaussian, got {target_distribution}"
            )
        self.target_distribution = target_distribution
        self.gaussian_sigma = gaussian_sigma
        self.fusion_gate = DualVisualFusion(dtype) if use_dual_visual_fusion else None
        self.encoder = VisualMemoryEncoder(d_model, num_layers, num_heads, ffn_dim, dropout, dtype)
        self.decoder = CrosshairAttentionDecoder(d_model, num_layers, num_heads, ffn_dim, dropout, use_crosshair,
                                                 dtype)
        self.readout = DirectCrossAttentionReadout(num_heads, dtype)
        init_intentloc_weights(self, std=init_std, seed=seed)

    @property
    def dtype(self):
        return self.readout.head_mixing_logits.dtype

    def execute(self, raw_visual, query, contextual_visual=None, patch_centers=None, visual_padding_mask=None,
                query_padding_mask=None, patch_labels=None, sample_mask=None, points=None, grid_sizes=None,
                valid_np=None):
        """
        Args:
            raw_visual: raw visual tokens e_j, ``[B, N, D]``.
            query: semantic queries q^(0), ``[B, Q, D]``.
            contextual_visual: contextualized visual tokens h^v_j, ``[B, N, D]``.
            patch_centers: normalized patch centers c_j, ``[B, N, 2]`` (needed for crosshairs).
            visual_padding_mask / query_padding_mask: True marks padding.
            patch_labels: binary ``[B, Q, N]`` masks of patches intersecting the target box.
            sample_mask: ``[B]``, 0 for samples excluded from the loss.
            points / grid_sizes: normalized targets and patch grids, for the Gaussian target.
        """
        visual = raw_visual
        if self.fusion_gate is not None and contextual_visual is not None:
            visual = self.fusion_gate(raw_visual, contextual_visual)
        memory = self.encoder(visual, visual_padding_mask)
        if self.use_crosshair and patch_centers is None:
            raise ValueError("Crosshair Attention requires patch_centers.")
        final_logits, crosshairs = self.decoder(query, memory, patch_centers, visual_padding_mask)
        patch_logits = self.readout(final_logits, visual_padding_mask)
        out = IntentLocHeadOutput(
            patch_probs=ops.softmax(patch_logits, dim=-1),
            patch_logits=patch_logits,
            crosshairs=crosshairs,
        )
        if patch_labels is not None:
            if self.target_distribution == "gaussian":
                if points is None or grid_sizes is None:
                    raise ValueError("The Gaussian target needs points and grid_sizes.")
                target = gaussian_patch_distribution(points, patch_centers, grid_sizes, self.gaussian_sigma)
                if visual_padding_mask is not None:
                    target = jt.where(visual_padding_mask.unsqueeze(1), jt.zeros_like(target), target)
                    target = target / jt.maximum(target.sum(dim=-1, keepdims=True), 1e-8)
                # Mass marks which queries carry a real target, as for the uniform case.
                mass = ops.f32(patch_labels).sum(dim=-1)
            else:
                target, mass = target_patch_distribution(patch_labels)
            out.patch_loss = patch_kl_loss(patch_logits, target, visual_padding_mask, query_padding_mask,
                                           sample_mask)
            if crosshairs:
                out.crosshair_loss = crosshair_loss(crosshairs, target, mass, patch_centers, query_padding_mask,
                                                    sample_mask, valid_np=valid_np)
        return out


def _assign(var: jt.Var, value: np.ndarray) -> None:
    var.update(jt.array(np.ascontiguousarray(value, dtype=np.float32)).cast(var.dtype))


def init_intentloc_weights(module: nn.Module, std: float = 0.02, seed=None) -> None:
    """Initialization of the IntentLoc head (same distributions as the PyTorch code).

    Children are initialized first, so containers can override their children
    (e.g. the zero-initialized crosshair output layer).
    """
    rng = np.random.default_rng(seed)
    mods = module.modules()
    for m in reversed(mods):  # children before parents
        if isinstance(m, Linear):
            _assign(m.weight, rng.normal(0.0, std, m.weight.shape))
            if m.bias is not None:
                _assign(m.bias, np.zeros(m.bias.shape))
        elif isinstance(m, LayerNorm):
            _assign(m.weight, np.ones(m.weight.shape))
            _assign(m.bias, np.zeros(m.bias.shape))
        elif isinstance(m, MultiheadAttention):
            fan_out, fan_in = m.in_proj_weight.shape
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            _assign(m.in_proj_weight, rng.uniform(-bound, bound, m.in_proj_weight.shape))
            _assign(m.in_proj_bias, np.zeros(m.in_proj_bias.shape))
            if m.out_proj is not None:  # nn.MultiheadAttention's out_proj (re-initialized by apply below)
                pass
    for m in mods:
        if isinstance(m, Crosshair):
            _assign(m.fc2.weight, np.zeros(m.fc2.weight.shape))
            _assign(m.fc2.bias, np.zeros(m.fc2.bias.shape))
            _assign(m.spatial_scale, np.zeros(m.spatial_scale.shape))
        elif isinstance(m, DualVisualFusion):
            _assign(m.gate_logit, np.zeros(m.gate_logit.shape))
        elif isinstance(m, DirectCrossAttentionReadout):
            _assign(m.head_mixing_logits, np.zeros(m.head_mixing_logits.shape))


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class IntentLocOutput(dict):
    """Dict with attribute access (``out.loss``, ``out.patch_loss``, ...)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e


class IntentLocForConditionalGeneration(Qwen2_5_VLForConditionalGeneration):
    """Qwen2.5-VL backbone + IntentLoc head (IntentLoc-GUI in the paper)."""

    def __init__(self, config, dtype="bfloat16", head_seed=None):
        resolve_intentloc_config(config)
        super().__init__(config, dtype)
        self.intentloc_head = IntentLocHead(
            d_model=config.hidden_size,
            num_layers=config.intentloc_num_layers,
            num_heads=config.intentloc_num_heads,
            ffn_dim=config.intentloc_ffn_dim,
            dropout=config.intentloc_dropout,
            use_dual_visual_fusion=config.use_dual_visual_fusion,
            use_crosshair=config.use_crosshair,
            target_distribution=config.target_distribution,
            gaussian_sigma=config.gaussian_sigma,
            dtype=dtype,
            init_std=config.initializer_range,
            seed=head_seed,
        )
        self.lm_loss_weight = 0.0
        self.patch_loss_weight = 1.0
        self.crosshair_loss_weight = config.crosshair_loss_weight
        self.dtype = dtype

    # -- loading / saving ----------------------------------------------------

    @classmethod
    def from_pretrained(cls, path: str, config: Optional[Config] = None, dtype="bfloat16",
                        key_mapping: Optional[Dict[str, str]] = None, head_seed=None, verbose=True):
        """Load an HF-format checkpoint (base Qwen2.5-VL or IntentLoc, incl. pre-release ones)."""
        config = config or Config.from_pretrained(path)
        key_mapping = LEGACY_KEY_MAPPING if key_mapping is None else key_mapping
        model = cls(config, dtype=dtype, head_seed=head_seed)
        params = dict(model.named_parameters())
        loaded, unexpected = set(), []
        ignore = [re.compile(p) for p in KEYS_TO_IGNORE_ON_LOAD_UNEXPECTED]
        for key, arr, _ in iter_checkpoint(path):
            name = rename_key(key, key_mapping)
            if name not in params:
                if not any(p.search(name) for p in ignore):
                    unexpected.append(name)
                continue
            var = params[name]
            if tuple(arr.shape) != tuple(var.shape) and not (arr.ndim == 0 and tuple(var.shape) == (1,)):
                raise ValueError(f"Shape mismatch for {name}: checkpoint {arr.shape} vs model {tuple(var.shape)}")
            _assign(var, arr.reshape(var.shape))
            loaded.add(name)
            if len(loaded) % 64 == 0:
                jt.sync_all()
        jt.sync_all()
        tied = getattr(config, "tie_word_embeddings", False)
        missing = [n for n in params if n not in loaded and not (tied and n == "lm_head.weight")]
        if verbose:
            head_missing = [n for n in missing if n.startswith("intentloc_head.")]
            other_missing = [n for n in missing if not n.startswith("intentloc_head.")]
            if head_missing:
                rank0_print(f"[load] {len(head_missing)} IntentLoc head parameters newly initialized.")
            if other_missing:
                rank0_print(f"[load] WARNING: missing parameters (left at init): {other_missing}")
            if unexpected:
                rank0_print(f"[load] WARNING: unexpected checkpoint keys ignored: {unexpected}")
        model.eval()
        return model

    def state_arrays(self):
        """Yield ``(name, fp32 numpy array, safetensors dtype tag)`` for saving."""
        tag = "BF16" if ops.dtype_name(self.dtype) == "bfloat16" else "F32"
        tied = getattr(self.config, "tie_word_embeddings", False)
        for name, p in self.named_parameters():
            if tied and name == "lm_head.weight":
                continue
            arr = ops.f32(p).numpy()
            if name.endswith(SCALAR_PARAM_SUFFIXES):
                arr = arr.reshape(())  # 0-dim in PyTorch; Jittor stores scalars as [1]
            yield name, arr, tag

    def save_pretrained(self, path: str, tokenizer_src: Optional[str] = None) -> None:
        os.makedirs(path, exist_ok=True)
        self.config.architectures = ["IntentLocForConditionalGeneration"]
        self.config.torch_dtype = "bfloat16" if ops.dtype_name(self.dtype) == "bfloat16" else "float32"
        self.config.save_pretrained(path)
        save_sharded(self.state_arrays(), path)
        if tokenizer_src:
            copy_tokenizer_files(tokenizer_src, path)

    def set_loss_weights(self, lm: float, patch: float, crosshair: float) -> None:
        """A weight <= 0 disables the corresponding loss."""
        self.lm_loss_weight = lm
        self.patch_loss_weight = patch
        self.crosshair_loss_weight = crosshair

    def resize_token_embeddings(self, new_size: int) -> None:
        """Resize input (and untied output) embeddings; extra rows start at the mean embedding."""
        def resized(w):
            old = w.shape[0]
            if new_size == old:
                return w
            if new_size < old:
                return w[:new_size].clone()
            mean = ops.to_dtype(ops.f32(w).mean(dim=0, keepdims=True), w.dtype)
            return jt.concat([w, mean.broadcast((new_size - old, w.shape[1]))], dim=0)

        emb = self.model.embed_tokens
        emb.weight = resized(emb.weight)
        if getattr(self.config, "tie_word_embeddings", False):
            self.lm_head.weight = emb.weight
        else:
            self.lm_head.weight = resized(self.lm_head.weight)
        self.config.vocab_size = new_size

    # -- backbone ------------------------------------------------------------

    def _embed_inputs(self, input_ids: np.ndarray, pixel_values, image_grid_thw):
        ids = jt.array(np.asarray(input_ids, dtype=np.int32))
        inputs_embeds = self.model.embed_tokens(ids)
        if pixel_values is None:
            return inputs_embeds
        if not isinstance(pixel_values, jt.Var):
            pixel_values = jt.array(np.asarray(pixel_values, dtype=np.float32))
        frozen = all(p.is_stop_grad() for p in self.visual.parameters())
        if frozen:
            with jt.no_grad():
                image_embeds = self.visual(ops.to_dtype(pixel_values, self.visual.dtype), image_grid_thw).detach()
        else:
            image_embeds = self.visual(ops.to_dtype(pixel_values, self.visual.dtype), image_grid_thw)
        image_mask = np.asarray(input_ids) == self.config.image_token_id
        n_tokens = int(image_mask.sum())
        if n_tokens != image_embeds.shape[0]:
            raise ValueError(
                f"Image features and image tokens do not match: tokens {n_tokens}, features {image_embeds.shape[0]}"
            )
        # masked_scatter: the k-th image token takes the k-th image feature row
        bsz, seq = image_mask.shape
        src = np.zeros(bsz * seq, dtype=np.int32)
        flat = image_mask.reshape(-1)
        src[flat] = np.arange(n_tokens, dtype=np.int32)
        scattered = ops.to_dtype(image_embeds, inputs_embeds.dtype)[jt.array(src)].reshape(bsz, seq, -1)
        mask = jt.array(image_mask).unsqueeze(-1)
        return jt.where(mask, scattered, inputs_embeds)

    def _run_backbone(self, input_ids, attention_mask, inputs_embeds, image_grid_thw):
        position_ids, rope_deltas = self.get_rope_index(input_ids, image_grid_thw, attention_mask)
        self.rope_deltas = rope_deltas
        return self.model(inputs_embeds, position_ids, attention_mask)

    def _grid_sizes(self, image_grid_thw) -> List[Tuple[int, int]]:
        merge = int(self.visual.spatial_merge_size)
        sizes = []
        for t, h, w in np.asarray(image_grid_thw).reshape(-1, 3).tolist():
            if int(t) != 1:
                raise ValueError("IntentLoc supports single images only (temporal grid must be 1).")
            sizes.append((int(h) // merge, int(w) // merge))
        return sizes

    def _gather_head_inputs(self, input_ids, inputs_embeds, hidden_states, image_grid_thw,
                            patch_labels=None, points=None):
        """Collect per-sample raw/contextual visual tokens, queries and labels, then pad."""
        input_ids = np.asarray(input_ids)
        batch_size, seq_len = input_ids.shape
        grids = self._grid_sizes(image_grid_thw)
        if len(grids) != batch_size:
            raise ValueError(f"Expected one image per sample, got {len(grids)} images for {batch_size} samples.")
        use_dual = self.intentloc_head.fusion_gate is not None
        visual_mask = input_ids == self.config.image_token_id
        query_mask = input_ids == self.config.placeholder_token_id
        vis_idx, q_idx, has_target = [], [], []
        for i in range(batch_size):
            v = np.nonzero(visual_mask[i])[0]
            if len(v) != grids[i][0] * grids[i][1]:
                raise ValueError(f"Sample {i}: {len(v)} visual tokens do not match grid {grids[i]}.")
            q = np.nonzero(query_mask[i])[0]
            ok = len(q) > 0
            if not ok:
                # e.g. the placeholder was truncated away: keep a dummy query that is masked from the loss
                q = np.array([seq_len - 1])
            vis_idx.append(v + i * seq_len)
            q_idx.append(q + i * seq_len)
            has_target.append(ok)
        n_vis = [len(v) for v in vis_idx]
        n_q = [len(q) for q in q_idx]
        max_v, max_q = max(n_vis), max(n_q)
        pad_row = batch_size * seq_len  # index of an appended all-zero row

        def padded(idx_list, length):
            out = np.full((batch_size, length), pad_row, dtype=np.int32)
            for i, idx in enumerate(idx_list):
                out[i, : len(idx)] = idx
            return out

        vis_gather, q_gather = padded(vis_idx, max_v), padded(q_idx, max_q)
        d = inputs_embeds.shape[-1]
        dtype = inputs_embeds.dtype

        def gather(x, index):
            flat = jt.concat([x.reshape(-1, d), jt.zeros((1, d), dtype=x.dtype)], dim=0)
            return flat[jt.array(index.reshape(-1))].reshape(batch_size, index.shape[1], d)

        raw_pad = gather(inputs_embeds, vis_gather)
        ctx_pad = gather(hidden_states, vis_gather) if use_dual else None
        query_pad = gather(hidden_states, q_gather)
        centers = np.zeros((batch_size, max_v, 2), dtype=np.float32)
        visual_padding = np.ones((batch_size, max_v), dtype=bool)
        query_padding = np.ones((batch_size, max_q), dtype=bool)
        label_pad = np.zeros((batch_size, max_q, max_v), dtype=np.float32) if patch_labels is not None else None
        point_pad = np.zeros((batch_size, max_q, 2), dtype=np.float32) if points is not None else None
        for i in range(batch_size):
            centers[i, : n_vis[i]] = patch_centers_for_grid(*grids[i], dtype)
            visual_padding[i, : n_vis[i]] = False
            query_padding[i, : n_q[i]] = False
            if point_pad is not None:
                sample_points = np.asarray(points[i], dtype=np.float32).reshape(-1, 2)
                point_pad[i, : min(n_q[i], sample_points.shape[0])] = sample_points[: n_q[i]]
            if label_pad is not None:
                if has_target[i]:
                    lab = np.asarray(patch_labels[i], dtype=np.float32)
                    if lab.shape[0] != n_q[i]:
                        raise ValueError(f"Sample {i}: {lab.shape[0]} patch label rows but {n_q[i]} placeholders.")
                else:
                    lab = np.zeros((1, n_vis[i]), dtype=np.float32)
                    lab[:, : min(4, n_vis[i])] = 1.0
                label_pad[i, : n_q[i], : n_vis[i]] = lab
        sample_mask = np.asarray(has_target, dtype=np.float32)
        valid_np = None
        if label_pad is not None:
            valid_np = (label_pad.sum(-1) > 0) & ~query_padding & sample_mask.astype(bool)[:, None]
        return dict(
            raw_visual=raw_pad,
            query=query_pad,
            contextual_visual=ctx_pad,
            patch_centers=ops.to_dtype(jt.array(centers), dtype),
            visual_padding_mask=jt.array(visual_padding),
            query_padding_mask=jt.array(query_padding),
            patch_labels=None if label_pad is None else jt.array(label_pad),
            sample_mask=ops.to_dtype(jt.array(sample_mask), dtype),
            points=None if point_pad is None else ops.to_dtype(jt.array(point_pad), dtype),
            grid_sizes=grids,
            valid_np=valid_np,
        ), n_vis, n_q, grids

    # -- training forward ----------------------------------------------------

    def execute(self, input_ids, attention_mask=None, labels=None, pixel_values=None, image_grid_thw=None,
                patch_labels=None, points=None):
        """Training forward. ``labels`` drive the (optional) LM loss on the action text;
        ``patch_labels`` (one ``[Q_i, N_i]`` array per sample) drive the IntentLoc losses.
        Token-level inputs (ids, masks, labels, grids) are numpy arrays."""
        input_ids = np.asarray(input_ids)
        inputs_embeds = self._embed_inputs(input_ids, pixel_values, image_grid_thw)
        hidden_states = self._run_backbone(input_ids, attention_mask, inputs_embeds, image_grid_thw)

        lm_loss = None
        if labels is not None and self.lm_loss_weight > 0:
            labels = np.asarray(labels)
            shift_labels = labels[:, 1:].reshape(-1)
            valid = np.nonzero(shift_labels != -100)[0]
            if len(valid) > 0:
                d = self.config.hidden_size
                rows = (valid // (labels.shape[1] - 1)) * labels.shape[1] + valid % (labels.shape[1] - 1)
                shift_hidden = hidden_states.reshape(-1, d)[jt.array(rows.astype(np.int32))]
                logits = ops.f32(self.lm_head(shift_hidden))
                target = jt.array(shift_labels[valid].astype(np.int32))
                lse = jt.log(jt.exp(logits - logits.max(dim=-1, keepdims=True)).sum(dim=-1)) + logits.max(dim=-1)
                picked = logits.gather(1, target.reshape(-1, 1)).reshape(-1)
                lm_loss = (lse - picked).mean()  # cross_entropy(ignore_index=-100), mean over valid tokens

        patch_loss = xhair_loss = None
        patch_probs = None
        if patch_labels is not None:
            head_inputs, n_vis, n_q, _ = self._gather_head_inputs(
                input_ids, inputs_embeds, hidden_states, image_grid_thw, patch_labels, points
            )
            head_out = self.intentloc_head(**head_inputs)
            patch_loss, xhair_loss = head_out.patch_loss, head_out.crosshair_loss
            if not self.is_training():
                patch_probs = [head_out.patch_probs[i, : n_q[i], : n_vis[i]].detach() for i in range(len(n_vis))]

        losses = []
        if lm_loss is not None:
            losses.append(self.lm_loss_weight * lm_loss)
        if patch_loss is not None and self.patch_loss_weight > 0:
            losses.append(self.patch_loss_weight * patch_loss)
        if xhair_loss is not None and self.crosshair_loss_weight > 0:
            losses.append(self.crosshair_loss_weight * xhair_loss)
        loss = sum(losses) if losses else None
        self._last_losses = {"lm_loss": lm_loss, "patch_loss": patch_loss, "crosshair_loss": xhair_loss}
        return IntentLocOutput(loss=loss, lm_loss=lm_loss, patch_loss=patch_loss, crosshair_loss=xhair_loss,
                               patch_probs=patch_probs, rope_deltas=self.rope_deltas)

    # -- inference -----------------------------------------------------------

    def locate(self, input_ids, attention_mask, pixel_values, image_grid_thw) -> Dict:
        """Single-pass inference for a batch of size 1 whose prompt already contains
        the placeholder token. Returns the patch distribution and the crosshairs."""
        input_ids = np.asarray(input_ids)
        if input_ids.shape[0] != 1:
            raise ValueError("locate() expects a batch of size 1.")
        with jt.no_grad():
            inputs_embeds = self._embed_inputs(input_ids, pixel_values, image_grid_thw)
            hidden = self._run_backbone(input_ids, attention_mask, inputs_embeds, image_grid_thw)
            head_inputs, _, _, grids = self._gather_head_inputs(input_ids, inputs_embeds, hidden, image_grid_thw)
            if not bool(head_inputs["sample_mask"].numpy()[0]):
                raise ValueError("No placeholder token found in the prompt.")
            head_dtype = self.intentloc_head.dtype
            for key in ("raw_visual", "query", "contextual_visual"):
                if head_inputs[key] is not None:
                    head_inputs[key] = ops.to_dtype(head_inputs[key], head_dtype)
            for key in ("patch_labels", "sample_mask", "valid_np", "points", "grid_sizes"):
                head_inputs.pop(key, None)
            # No padding with batch size 1.
            head_inputs["visual_padding_mask"] = None
            head_inputs["query_padding_mask"] = None
            head_out = self.intentloc_head(**head_inputs)
        n_height, n_width = grids[0]
        return {
            "patch_probs": head_out.patch_probs[0],                         # [Q, N]
            "crosshairs": [c[0] for c in head_out.crosshairs],             # L x [Q, 2]
            "n_height": n_height,
            "n_width": n_width,
        }
