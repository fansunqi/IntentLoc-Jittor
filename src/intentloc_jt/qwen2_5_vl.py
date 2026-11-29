"""Qwen2.5-VL in Jittor (vision tower + M-RoPE language model).

A port of ``transformers==4.51.3`` ``modeling_qwen2_5_vl.py`` (the version the
PyTorch IntentLoc implementation subclasses). Module / parameter names are
identical to the HF implementation, so HF checkpoints load key-by-key:

    visual.patch_embed.proj.weight, visual.blocks.{i}.{norm1,norm2,attn.qkv,attn.proj,mlp.*},
    visual.merger.{ln_q,mlp.0,mlp.2}, model.embed_tokens, model.layers.{i}.*, model.norm, lm_head

Attention uses :func:`intentloc_jt.ops.attention` (exact, memory-efficient).
"""

import math
from typing import List, Optional, Sequence, Tuple

import jittor as jt
import numpy as np
from jittor import nn

from intentloc_jt import ops
from intentloc_jt.ops import Embedding, Linear, RMSNorm


def _act(name: str):
    if name == "silu":
        return ops.silu
    if name in ("gelu", "gelu_pytorch_tanh"):
        return ops.gelu
    raise ValueError(f"Unsupported activation {name}")


def rotate_half(x: jt.Var) -> jt.Var:
    half = x.shape[-1] // 2
    return jt.concat([-x[..., half:], x[..., :half]], dim=-1)


# ---------------------------------------------------------------------------
# Gradient checkpointing
# ---------------------------------------------------------------------------

class _Checkpoint(jt.Function):
    """Run ``fn`` without saving activations; recompute it in backward.

    ``tensors`` are differentiable inputs, ``params`` the trainable parameters
    used inside ``fn`` (passed explicitly so Jittor routes their gradients).
    """

    def __init__(self, fn, n_tensors):
        self.fn, self.n_tensors = fn, n_tensors

    def execute(self, *args):
        tensors = args[: self.n_tensors]
        self.saved = [t.detach() for t in tensors]
        self.params = list(args[self.n_tensors:])
        with jt.no_grad():
            out = self.fn(*[t.detach() for t in tensors])
        return out.detach()

    def grad(self, g):
        inputs = []
        for t in self.saved:
            t = t.detach()
            t.start_grad()
            inputs.append(t)
        out = self.fn(*inputs)
        targets = inputs + self._param_refs
        grads = jt.grad((ops.f32(out) * ops.f32(g)).sum(), targets)
        return tuple(gr if gr is None else ops.to_dtype(gr, tg.dtype) for gr, tg in zip(grads, targets))


def checkpoint(fn, tensors: Sequence[jt.Var], params: Sequence[jt.Var]):
    """Activation checkpointing (``torch.utils.checkpoint``, non-reentrant semantics)."""
    tensors = list(tensors)
    if jt.flags.no_grad or (all(t.is_stop_grad() for t in tensors) and not params):
        return fn(*tensors)
    f = _Checkpoint(fn, len(tensors))
    f._param_refs = list(params)  # the real parameter Vars (not the taped copies)
    return f(*tensors, *params)


def trainable(params: Sequence[jt.Var]) -> List[jt.Var]:
    return [p for p in params if not p.is_stop_grad()]


# ---------------------------------------------------------------------------
# Vision tower
# ---------------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Conv3d with kernel == stride, i.e. a linear map of each flattened patch."""

    def __init__(self, patch_size, temporal_patch_size, in_channels, embed_dim, dtype):
        super().__init__()
        self.embed_dim = embed_dim
        self.proj = nn.Module()
        self.proj.weight = jt.zeros((embed_dim, in_channels, temporal_patch_size, patch_size, patch_size), dtype=dtype)

    def execute(self, x: jt.Var) -> jt.Var:
        w = self.proj.weight.reshape(self.embed_dim, -1)
        return ops.linear(ops.to_dtype(x, w.dtype), w)


class VisionMLP(nn.Module):
    def __init__(self, dim, hidden, act, dtype):
        super().__init__()
        self.gate_proj = Linear(dim, hidden, bias=True, dtype=dtype)
        self.up_proj = Linear(dim, hidden, bias=True, dtype=dtype)
        self.down_proj = Linear(hidden, dim, bias=True, dtype=dtype)
        self.act = _act(act)

    def execute(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


def segments_from_cu(cu: Sequence[int]) -> List[Tuple[int, int]]:
    return [(int(cu[i - 1]), int(cu[i])) for i in range(1, len(cu)) if cu[i] > cu[i - 1]]


class SegmentPacking:
    """Pack variable-length segments of a sequence into a padded batch.

    Equivalent to block-diagonal attention over ``cu_seqlens`` (the HF
    implementations use a dense block-diagonal mask or FlashAttention varlen).
    """

    def __init__(self, segments: List[Tuple[int, int]], seq_len: int):
        lengths = [e - s for s, e in segments]
        self.n, self.max_len = len(segments), max(lengths)
        self.uniform = all(l == self.max_len for l in lengths) and segments[0][0] == 0 and \
            segments[-1][1] == seq_len and self.n * self.max_len == seq_len
        if not self.uniform:
            gather = np.zeros((self.n, self.max_len), dtype=np.int32)
            pad = np.ones((self.n, self.max_len), dtype=bool)
            scatter = np.zeros(seq_len, dtype=np.int32)
            for i, (s, e) in enumerate(segments):
                gather[i, : e - s] = np.arange(s, e)
                pad[i, : e - s] = False
                scatter[s:e] = i * self.max_len + np.arange(e - s)
            self.gather = jt.array(gather.reshape(-1))
            self.pad = jt.array(pad)
            self.scatter = jt.array(scatter)

    def pack(self, x: jt.Var) -> jt.Var:  # [S, ...] -> [n, max_len, ...]
        if self.uniform:
            return x.reshape(self.n, self.max_len, *x.shape[1:])
        return x[self.gather].reshape(self.n, self.max_len, *x.shape[1:])

    def unpack(self, x: jt.Var) -> jt.Var:  # [n, max_len, ...] -> [S, ...]
        if self.uniform:
            return x.reshape(self.n * self.max_len, *x.shape[2:])
        return x.reshape(self.n * self.max_len, *x.shape[2:])[self.scatter]

    @property
    def key_padding_mask(self):
        return None if self.uniform else self.pad


class VisionAttention(nn.Module):
    def __init__(self, dim, num_heads, dtype):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = Linear(dim, dim * 3, bias=True, dtype=dtype)
        self.proj = Linear(dim, dim, bias=True, dtype=dtype)

    def execute(self, x: jt.Var, packing: SegmentPacking, cos: jt.Var, sin: jt.Var) -> jt.Var:
        seq = x.shape[0]
        qkv = self.qkv(x).reshape(seq, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        # apply_rotary_pos_emb_vision: fp32 rotation, cast back
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
        qf, kf = ops.f32(q), ops.f32(k)
        q = ops.to_dtype(qf * c + rotate_half(qf) * s, x.dtype)
        k = ops.to_dtype(kf * c + rotate_half(kf) * s, x.dtype)
        # [S, H, D] -> [n, H, Lseg, D]
        q, k, v = (packing.pack(t).transpose(0, 2, 1, 3) for t in (q, k, v))
        out = ops.attention(q, k, v, key_padding_mask=packing.key_padding_mask)
        out = packing.unpack(out.transpose(0, 2, 1, 3)).reshape(seq, -1)
        return self.proj(out)


class VisionBlock(nn.Module):
    def __init__(self, vc, dtype):
        super().__init__()
        self.norm1 = RMSNorm(vc.hidden_size, eps=1e-6, dtype=dtype)
        self.norm2 = RMSNorm(vc.hidden_size, eps=1e-6, dtype=dtype)
        self.attn = VisionAttention(vc.hidden_size, vc.num_heads, dtype)
        self.mlp = VisionMLP(vc.hidden_size, vc.intermediate_size, vc.hidden_act, dtype)

    def execute(self, x, packing, cos, sin):
        x = x + self.attn(self.norm1(x), packing, cos, sin)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    def __init__(self, dim, context_dim, spatial_merge_size, dtype):
        super().__init__()
        self.hidden_size = context_dim * spatial_merge_size ** 2
        self.ln_q = RMSNorm(context_dim, eps=1e-6, dtype=dtype)
        self.mlp = nn.ModuleList([
            Linear(self.hidden_size, self.hidden_size, dtype=dtype),
            nn.Identity(),
            Linear(self.hidden_size, dim, dtype=dtype),
        ])

    def execute(self, x):
        x = self.ln_q(x).reshape(-1, self.hidden_size)
        return self.mlp[2](ops.gelu(self.mlp[0](x)))


class VisionTransformer(nn.Module):
    def __init__(self, vc, dtype):
        super().__init__()
        self.spatial_merge_size = vc.spatial_merge_size
        self.patch_size = vc.patch_size
        self.fullatt_block_indexes = list(vc.fullatt_block_indexes)
        self.window_size = vc.window_size
        self.spatial_merge_unit = self.spatial_merge_size ** 2
        self.patch_embed = PatchEmbed(vc.patch_size, vc.temporal_patch_size, vc.in_channels, vc.hidden_size, dtype)
        head_dim = vc.hidden_size // vc.num_heads
        rot_dim = head_dim // 2
        # Qwen2_5_VisionRotaryEmbedding (computed in fp32 like the torch buffer)
        self.rot_inv_freq = 1.0 / (10000.0 ** (np.arange(0, rot_dim, 2, dtype=np.float32) / np.float32(rot_dim)))
        self.blocks = nn.ModuleList([VisionBlock(vc, dtype) for _ in range(vc.depth)])
        self.merger = PatchMerger(vc.out_hidden_size, vc.hidden_size, vc.spatial_merge_size, dtype)
        self.gradient_checkpointing = False

    @property
    def dtype(self):
        return self.patch_embed.proj.weight.dtype

    def rot_pos_emb(self, grid_thw: np.ndarray) -> np.ndarray:
        m = self.spatial_merge_size
        pos_ids = []
        for t, h, w in grid_thw:
            hpos = np.broadcast_to(np.arange(h)[:, None], (h, w))
            hpos = hpos.reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
            wpos = np.broadcast_to(np.arange(w)[None, :], (h, w))
            wpos = wpos.reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
            pos_ids.append(np.tile(np.stack([hpos, wpos], axis=-1), (t, 1)))
        pos_ids = np.concatenate(pos_ids, axis=0)
        max_grid = int(grid_thw[:, 1:].max())
        freqs = np.outer(np.arange(max_grid, dtype=np.float32), self.rot_inv_freq).astype(np.float32)
        return freqs[pos_ids].reshape(pos_ids.shape[0], -1)

    def get_window_index(self, grid_thw: np.ndarray):
        window_index, cu_window_seqlens, window_index_id = [], [0], 0
        vit_merger_window_size = self.window_size // self.spatial_merge_size // self.patch_size
        for grid_t, grid_h, grid_w in grid_thw:
            llm_h, llm_w = grid_h // self.spatial_merge_size, grid_w // self.spatial_merge_size
            index = np.arange(grid_t * llm_h * llm_w).reshape(grid_t, llm_h, llm_w)
            pad_h = vit_merger_window_size - llm_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_w % vit_merger_window_size
            nwh = (llm_h + pad_h) // vit_merger_window_size
            nww = (llm_w + pad_w) // vit_merger_window_size
            padded = np.pad(index, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=-100)
            padded = padded.reshape(grid_t, nwh, vit_merger_window_size, nww, vit_merger_window_size)
            padded = padded.transpose(0, 1, 3, 2, 4).reshape(grid_t, nwh * nww, vit_merger_window_size,
                                                              vit_merger_window_size)
            seqlens = (padded != -100).sum(axis=(2, 3)).reshape(-1)
            padded = padded.reshape(-1)
            window_index.append(padded[padded != -100] + window_index_id)
            cu_tmp = np.cumsum(seqlens) * self.spatial_merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_tmp.tolist())
            window_index_id += int(grid_t * llm_h * llm_w)
        return np.concatenate(window_index), cu_window_seqlens

    def execute(self, pixel_values: jt.Var, grid_thw: np.ndarray) -> jt.Var:
        grid_thw = np.asarray(grid_thw, dtype=np.int64).reshape(-1, 3)
        x = self.patch_embed(pixel_values)
        rotary = self.rot_pos_emb(grid_thw)
        window_index, cu_window = self.get_window_index(grid_thw)
        cu_window = np.unique(np.asarray(cu_window))  # unique_consecutive on a sorted list
        seq_len = x.shape[0]
        unit = self.spatial_merge_unit
        widx = jt.array(window_index.astype(np.int32))
        x = x.reshape(seq_len // unit, unit, -1)[widx].reshape(seq_len, -1)
        rotary = rotary.reshape(seq_len // unit, unit, -1)[window_index].reshape(seq_len, -1)
        emb = np.concatenate([rotary, rotary], axis=-1)
        cos, sin = jt.array(np.cos(emb).astype(np.float32)), jt.array(np.sin(emb).astype(np.float32))
        cu = np.concatenate([[0], np.cumsum(np.repeat(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]))])
        full_pack = SegmentPacking(segments_from_cu(cu), seq_len)
        window_pack = SegmentPacking(segments_from_cu(cu_window), seq_len)
        for i, blk in enumerate(self.blocks):
            pack = full_pack if i in self.fullatt_block_indexes else window_pack
            if self.gradient_checkpointing and self.is_training():
                x = checkpoint(lambda h, b=blk, p=pack: b(h, p, cos, sin), [x], trainable(blk.parameters()))
            else:
                x = blk(x, pack, cos, sin)
        x = self.merger(x)
        reverse = jt.array(np.argsort(window_index, kind="stable").astype(np.int32))
        return x[reverse]


# ---------------------------------------------------------------------------
# Language model
# ---------------------------------------------------------------------------

class TextMLP(nn.Module):
    def __init__(self, cfg, dtype):
        super().__init__()
        self.gate_proj = Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=dtype)
        self.up_proj = Linear(cfg.hidden_size, cfg.intermediate_size, bias=False, dtype=dtype)
        self.down_proj = Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, dtype=dtype)
        self.act = _act(cfg.hidden_act)

    def execute(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section):
    """cos/sin: ``[3, B, L, D]`` -> sections of (t, h, w) -> ``[B, 1, L, D]``."""
    sections = list(mrope_section) * 2
    bounds = np.cumsum([0] + sections)
    cos = jt.concat([cos[i % 3, :, :, int(bounds[i]): int(bounds[i + 1])] for i in range(len(sections))], dim=-1)
    sin = jt.concat([sin[i % 3, :, :, int(bounds[i]): int(bounds[i + 1])] for i in range(len(sections))], dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    q_embed = q * cos + rotate_half(q) * sin
    k_embed = k * cos + rotate_half(k) * sin
    return q_embed, k_embed


class TextAttention(nn.Module):
    def __init__(self, cfg, dtype):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // self.num_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.groups = self.num_heads // self.num_kv_heads
        self.mrope_section = cfg.rope_scaling["mrope_section"]
        self.q_proj = Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=True, dtype=dtype)
        self.k_proj = Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True, dtype=dtype)
        self.v_proj = Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True, dtype=dtype)
        self.o_proj = Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False, dtype=dtype)

    def execute(self, x, cos, sin, key_padding_mask):
        bsz, q_len, _ = x.shape
        q = self.q_proj(x).reshape(bsz, q_len, -1, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(bsz, q_len, -1, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(bsz, q_len, -1, self.head_dim).transpose(0, 2, 1, 3)
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self.mrope_section)
        if self.groups > 1:  # repeat_kv
            k = k.unsqueeze(2).broadcast((bsz, self.num_kv_heads, self.groups, q_len, self.head_dim)).reshape(
                bsz, self.num_heads, q_len, self.head_dim)
            v = v.unsqueeze(2).broadcast((bsz, self.num_kv_heads, self.groups, q_len, self.head_dim)).reshape(
                bsz, self.num_heads, q_len, self.head_dim)
        out = ops.attention(q, k, v, causal=True, key_padding_mask=key_padding_mask)
        out = out.transpose(0, 2, 1, 3).reshape(bsz, q_len, -1)
        return self.o_proj(out)


class DecoderLayer(nn.Module):
    def __init__(self, cfg, dtype):
        super().__init__()
        self.self_attn = TextAttention(cfg, dtype)
        self.mlp = TextMLP(cfg, dtype)
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)

    def execute(self, x, cos, sin, key_padding_mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, key_padding_mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    def __init__(self, cfg, dtype):
        super().__init__()
        self.config = cfg
        self.embed_tokens = Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dtype)
        self.layers = nn.ModuleList([DecoderLayer(cfg, dtype) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, dtype=dtype)
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        # _compute_default_rope_parameters (fp32)
        self.rope_inv_freq = (1.0 / (cfg.rope_theta ** (np.arange(0, head_dim, 2, dtype=np.int64).astype(np.float32)
                                                        / np.float32(head_dim)))).astype(np.float32)
        self.gradient_checkpointing = False

    def rotary(self, position_ids: np.ndarray, dtype):
        """``[3, B, L]`` positions -> (cos, sin) ``[3, B, L, head_dim]`` in ``dtype``."""
        freqs = position_ids.astype(np.float32)[..., None] * self.rope_inv_freq  # exact fp32 products
        emb = np.concatenate([freqs, freqs], axis=-1)
        cos = ops.to_dtype(jt.array(np.cos(emb).astype(np.float32)), dtype)
        sin = ops.to_dtype(jt.array(np.sin(emb).astype(np.float32)), dtype)
        return cos, sin

    def execute(self, inputs_embeds: jt.Var, position_ids: np.ndarray, attention_mask: Optional[np.ndarray] = None):
        cos, sin = self.rotary(position_ids, inputs_embeds.dtype)
        kpm = None
        if attention_mask is not None and not np.asarray(attention_mask).astype(bool).all():
            kpm = jt.array(~np.asarray(attention_mask).astype(bool))
        x = inputs_embeds
        for layer in self.layers:
            if self.gradient_checkpointing and self.is_training():
                x = checkpoint(lambda h, l=layer: l(h, cos, sin, kpm), [x], trainable(layer.parameters()))
            else:
                x = layer(x, cos, sin, kpm)
        return self.norm(x)


def get_rope_index(config, input_ids: np.ndarray, image_grid_thw: Optional[np.ndarray],
                   attention_mask: Optional[np.ndarray] = None):
    """3D (t, h, w) M-RoPE position ids for text + images (``Qwen2_5_VLForConditionalGeneration.get_rope_index``)."""
    input_ids = np.asarray(input_ids)
    merge = config.vision_config.spatial_merge_size
    image_token_id, video_token_id = config.image_token_id, config.video_token_id
    vision_start_token_id = config.vision_start_token_id
    if image_grid_thw is None:
        if attention_mask is not None:
            am = np.asarray(attention_mask).astype(np.int64)
            pos = np.cumsum(am, -1) - 1
            pos = np.where(am == 0, 1, pos)
            pos = np.broadcast_to(pos[None], (3,) + pos.shape).copy()
            deltas = pos.max(0).max(-1, keepdims=True) + 1 - am.shape[-1]
        else:
            pos = np.broadcast_to(np.arange(input_ids.shape[1])[None, None], (3,) + input_ids.shape).copy()
            deltas = np.zeros((input_ids.shape[0], 1), dtype=np.int64)
        return pos, deltas

    image_grid_thw = np.asarray(image_grid_thw).reshape(-1, 3)
    if attention_mask is None:
        attention_mask = np.ones_like(input_ids)
    attention_mask = np.asarray(attention_mask)
    position_ids = np.ones((3,) + input_ids.shape, dtype=np.int64)
    image_index, deltas = 0, []
    for i in range(input_ids.shape[0]):
        ids = input_ids[i][attention_mask[i] == 1]
        starts = np.nonzero(ids == vision_start_token_id)[0]
        vision_tokens = ids[starts + 1]
        image_nums = int((vision_tokens == image_token_id).sum())
        video_nums = int((vision_tokens == video_token_id).sum())
        if video_nums:
            raise ValueError("Videos are not supported.")
        tokens = ids.tolist()
        llm_pos, st, remain = [], 0, image_nums
        for _ in range(image_nums):
            ed = tokens.index(image_token_id, st) if (image_token_id in tokens and remain > 0) else len(tokens) + 1
            t, h, w = (int(v) for v in image_grid_thw[image_index])
            image_index += 1
            remain -= 1
            gt, gh, gw = t, h // merge, w // merge
            text_len = ed - st
            st_idx = llm_pos[-1].max() + 1 if llm_pos else 0
            llm_pos.append(np.broadcast_to(np.arange(text_len)[None], (3, text_len)) + st_idx)
            second_per_grid_t = 0  # images
            t_index = (np.broadcast_to(np.arange(gt)[:, None], (gt, gh * gw)) * second_per_grid_t *
                       config.vision_config.tokens_per_second).astype(np.int64).reshape(-1)
            h_index = np.broadcast_to(np.arange(gh)[None, :, None], (gt, gh, gw)).reshape(-1)
            w_index = np.broadcast_to(np.arange(gw)[None, None, :], (gt, gh, gw)).reshape(-1)
            llm_pos.append(np.stack([t_index, h_index, w_index]) + text_len + st_idx)
            st = ed + gt * gh * gw
        if st < len(tokens):
            st_idx = llm_pos[-1].max() + 1 if llm_pos else 0
            text_len = len(tokens) - st
            llm_pos.append(np.broadcast_to(np.arange(text_len)[None], (3, text_len)) + st_idx)
        positions = np.concatenate(llm_pos, axis=1).reshape(3, -1)
        position_ids[:, i, attention_mask[i] == 1] = positions
        deltas.append(positions.max() + 1 - input_ids.shape[1])
    return position_ids, np.asarray(deltas).reshape(-1, 1)


class Qwen2_5_VLForConditionalGeneration(nn.Module):
    def __init__(self, config, dtype="bfloat16"):
        super().__init__()
        self.config = config
        self.visual = VisionTransformer(config.vision_config, dtype)
        self.model = TextModel(config, dtype)
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False, dtype=dtype)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_rope_index(self, input_ids, image_grid_thw, attention_mask=None):
        return get_rope_index(self.config, input_ids, image_grid_thw, attention_mask)

    def gradient_checkpointing_enable(self):
        self.visual.gradient_checkpointing = True
        self.model.gradient_checkpointing = True
