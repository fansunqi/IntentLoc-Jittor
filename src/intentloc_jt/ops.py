"""Numerically faithful Jittor building blocks.

Jittor evaluates element-wise ops and reductions on bf16 inputs in bf16, while
PyTorch's kernels (LayerNorm, softmax, GELU, SDPA / FlashAttention, ...) compute
internally in fp32 and round only the result. To reproduce the PyTorch
implementation, every non-trivial op here upcasts to fp32, computes, and casts
the result back to the input dtype. Matrix products use cuBLAS (fp32
accumulation) in the input dtype, as in PyTorch.

Attention is implemented as an exact, memory-efficient (query-chunked,
recompute-in-backward) custom op, since Jittor has no FlashAttention on CUDA.
"""

import math
from typing import Optional

import jittor as jt
import numpy as np
from jittor import nn

NEG_INF = -1e30  # finite "minus infinity" used for masking in fp32 logits

_FINFO_MIN = {
    "bfloat16": -3.3895313892515355e38,
    "float16": -65504.0,
    "float32": -3.4028234663852886e38,
}


def dtype_name(dtype) -> str:
    return str(dtype)


def finfo_min(dtype) -> float:
    """``torch.finfo(dtype).min``."""
    return _FINFO_MIN[dtype_name(dtype)]


def is_float32(x: jt.Var) -> bool:
    return dtype_name(x.dtype) == "float32"


def to_dtype(x: jt.Var, dtype) -> jt.Var:
    return x if dtype_name(x.dtype) == dtype_name(dtype) else x.cast(dtype)


def f32(x: jt.Var) -> jt.Var:
    return to_dtype(x, "float32")


# ---------------------------------------------------------------------------
# Matrix products
# ---------------------------------------------------------------------------

def matmul(a: jt.Var, b: jt.Var) -> jt.Var:
    """``a @ b`` with PyTorch's low-precision semantics: fp32 accumulation, output in the input dtype.

    Jittor (1.3.11) dispatches bf16/fp16 GEMMs to ``cublasGemmEx`` with ``CUBLAS_COMPUTE_16F``,
    which cuBLAS does not support for bf16 operands (undefined behaviour: it crashes for e.g. a
    single row times a 3584x3584 matrix). Low-precision operands are therefore upcast to fp32 and
    multiplied with a valid fp32 GEMM. bf16 values are exactly representable in fp32 and TF32, so
    this equals a bf16 GEMM with fp32 accumulation (as PyTorch / cuBLAS bf16 GEMMs do), up to
    accumulation order. ``jt.flags.use_tensorcore = 1`` (TF32 tensor cores) is used for bf16 models
    for speed; results stay within ~1 bf16 ulp of the fp32-accumulated product.
    """
    out_dtype = a.dtype
    if is_float32(a) and is_float32(b):
        return jt.matmul(a, b)
    return to_dtype(jt.matmul(f32(a), f32(b)), out_dtype)

# ---------------------------------------------------------------------------
# Element-wise / normalization
# ---------------------------------------------------------------------------

def gelu(x: jt.Var) -> jt.Var:
    """Exact (erf) GELU, ``torch.nn.GELU()``."""
    y = f32(x)
    y = 0.5 * y * (1.0 + jt.erf(y * (1.0 / math.sqrt(2.0))))
    return to_dtype(y, x.dtype)


def silu(x: jt.Var) -> jt.Var:
    y = f32(x)
    return to_dtype(y * jt.sigmoid(y), x.dtype)


def sigmoid(x: jt.Var) -> jt.Var:
    return to_dtype(jt.sigmoid(f32(x)), x.dtype)


def softplus(x: jt.Var) -> jt.Var:
    """``torch.nn.functional.softplus`` (beta=1, threshold=20)."""
    y = f32(x)
    out = jt.where(y > 20.0, y, jt.log(1.0 + jt.exp(jt.minimum(y, 20.0))))
    return to_dtype(out, x.dtype)


def softmax(x: jt.Var, dim: int = -1, out_dtype=None) -> jt.Var:
    y = f32(x)
    y = y - y.max(dim=dim, keepdims=True)
    e = jt.exp(y)
    out = e / e.sum(dim=dim, keepdims=True)
    return to_dtype(out, out_dtype or x.dtype)


def log_softmax(x: jt.Var, dim: int = -1) -> jt.Var:
    y = f32(x)
    y = y - y.max(dim=dim, keepdims=True)
    out = y - jt.log(jt.exp(y).sum(dim=dim, keepdims=True))
    return to_dtype(out, x.dtype)


def layer_norm(x: jt.Var, weight: jt.Var, bias: jt.Var, eps: float = 1e-5) -> jt.Var:
    """``torch.nn.functional.layer_norm`` over the last dim (fp32 compute)."""
    y = f32(x)
    mean = y.mean(dim=-1, keepdims=True)
    var = ((y - mean) ** 2).mean(dim=-1, keepdims=True)
    y = (y - mean) * jt.rsqrt(var + eps)
    y = y * f32(weight) + f32(bias)
    return to_dtype(y, x.dtype)


def rms_norm(x: jt.Var, weight: jt.Var, eps: float = 1e-6) -> jt.Var:
    """``Qwen2RMSNorm``: normalize in fp32, round to the input dtype, then scale."""
    y = f32(x)
    var = (y * y).mean(dim=-1, keepdims=True)
    y = to_dtype(y * jt.rsqrt(var + eps), x.dtype)
    return weight * y


def linear(x: jt.Var, weight: jt.Var, bias: Optional[jt.Var] = None) -> jt.Var:
    """``F.linear``; ``weight`` is ``[out, in]`` as in PyTorch."""
    x = to_dtype(x, weight.dtype)
    shape = x.shape
    y = matmul(x.reshape(-1, shape[-1]), weight.transpose(1, 0))
    if bias is not None:
        y = to_dtype(f32(y) + f32(bias), weight.dtype)
    return y.reshape(*shape[:-1], weight.shape[0])


def dropout(x: jt.Var, p: float, training: bool) -> jt.Var:
    if not training or p <= 0.0:
        return x
    keep = (jt.rand(x.shape) >= p).cast(x.dtype)
    return x * keep * (1.0 / (1.0 - p))


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, dtype="float32"):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = jt.zeros((out_features, in_features), dtype=dtype)
        self.bias = jt.zeros((out_features,), dtype=dtype) if bias else None

    def execute(self, x):
        return linear(x, self.weight, self.bias)


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, dtype="float32"):
        super().__init__()
        self.eps = eps
        self.weight = jt.ones((dim,), dtype=dtype)
        self.bias = jt.zeros((dim,), dtype=dtype)

    def execute(self, x):
        return layer_norm(x, self.weight, self.bias, self.eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, dtype="float32"):
        super().__init__()
        self.eps = eps
        self.weight = jt.ones((dim,), dtype=dtype)

    def execute(self, x):
        return rms_norm(x, self.weight, self.eps)


class Embedding(nn.Module):
    def __init__(self, num: int, dim: int, dtype="float32"):
        super().__init__()
        self.weight = jt.zeros((num, dim), dtype=dtype)

    def execute(self, ids):
        return self.weight[ids.reshape(-1)].reshape(*ids.shape, self.weight.shape[1])


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def _hash32(x: jt.Var) -> jt.Var:
    """lowbias32 integer hash on int32 storage (logical shifts emulated by masking)."""
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * jt.int32(0x7FEB352D)
    x = x ^ ((x >> 15) & 0x1FFFF)
    x = x * jt.int32(0x846CA68B - (1 << 32))
    x = x ^ ((x >> 16) & 0xFFFF)
    return x


def _dropout_keep(seed: int, batch: int, heads: int, q_start: int, q_end: int, s_len: int, p: float) -> jt.Var:
    """Deterministic keep-mask ``[B, H, Lc, S]`` for attention dropout.

    A counter-based hash of (seed, b, h, i, j), so forward and backward regenerate
    the identical mask without storing it (like the Philox RNG of SDPA kernels).
    """
    bh = jt.arange(batch * heads).int32().reshape(batch, heads, 1, 1)
    qi = jt.arange(q_start, q_end).int32().reshape(1, 1, -1, 1)
    kj = jt.arange(s_len).int32().reshape(1, 1, 1, -1)
    x = _hash32(bh * jt.int32(-1640531535) + jt.int32(seed))
    x = _hash32(x + qi * jt.int32(0x27D4EB2F))
    x = _hash32(x ^ kj)
    u = ((x >> 8) & 0xFFFFFF).float32() * (1.0 / 16777216.0)
    return (u >= p).float32()


def _chunk_bias(
    q_start: int,
    q_end: int,
    s_len: int,
    causal: bool,
    key_padding_mask: Optional[jt.Var],
    attn_bias: Optional[jt.Var],
) -> Optional[jt.Var]:
    """Additive fp32 bias for query rows [q_start, q_end): ``[B or 1, 1, Lc, S]``."""
    bias = None
    if attn_bias is not None:  # [B, L, S], shared across heads
        bias = f32(attn_bias[:, q_start:q_end]).unsqueeze(1)
    if causal:
        qi = jt.arange(q_start, q_end).reshape(-1, 1)
        ki = jt.arange(s_len).reshape(1, -1)
        c = jt.where(ki > qi, jt.float32(NEG_INF), jt.float32(0.0)).reshape(1, 1, q_end - q_start, s_len)
        bias = c if bias is None else bias + c
    if key_padding_mask is not None:  # [B, S], True = masked
        p = jt.where(key_padding_mask, jt.float32(NEG_INF), jt.float32(0.0))
        p = p.reshape(p.shape[0], 1, 1, s_len)
        bias = p if bias is None else bias + p
    return bias


def _num_chunks(batch, heads, q_len, s_len, budget_elems) -> int:
    rows = max(1, budget_elems // max(1, batch * heads * s_len))
    return max(1, math.ceil(q_len / rows))


def _attention_forward(q, k, v, scale, causal, key_padding_mask, attn_bias, budget, need_lse,
                       dropout_p=0.0, seed=0):
    batch, heads, q_len, _ = q.shape
    s_len = k.shape[2]
    n_chunks = _num_chunks(batch, heads, q_len, s_len, budget)
    rows = math.ceil(q_len / n_chunks)
    outs, lses = [], []
    for start in range(0, q_len, rows):
        end = min(q_len, start + rows)
        logits = jt.matmul(f32(q[:, :, start:end]), f32(k.transpose(0, 1, 3, 2))) * scale
        bias = _chunk_bias(start, end, s_len, causal, key_padding_mask, attn_bias)
        if bias is not None:
            logits = logits + bias
        m = logits.max(dim=-1, keepdims=True)
        e = jt.exp(logits - m)
        denom = e.sum(dim=-1, keepdims=True)
        p = e / denom
        if dropout_p > 0.0:
            p = p * _dropout_keep(seed, batch, heads, start, end, s_len, dropout_p) * (1.0 / (1.0 - dropout_p))
        outs.append(matmul(to_dtype(p, v.dtype), v))
        if need_lse:
            lses.append(m + jt.log(denom))
    out = outs[0] if len(outs) == 1 else jt.concat(outs, dim=2)
    lse = None
    if need_lse:
        lse = lses[0] if len(lses) == 1 else jt.concat(lses, dim=2)
    return out, lse


class _MemoryEfficientAttention(jt.Function):
    """Exact softmax attention; saves only (q, k, v, out, logsumexp) for backward."""

    def __init__(self, scale, causal, key_padding_mask, budget, dropout_p=0.0, seed=0):
        self.scale, self.causal, self.kpm, self.budget = scale, causal, key_padding_mask, budget
        self.dropout_p, self.seed = dropout_p, seed

    def execute(self, q, k, v, attn_bias=None):
        with jt.no_grad():
            out, lse = _attention_forward(
                q.detach(), k.detach(), v.detach(), self.scale, self.causal, self.kpm,
                None if attn_bias is None else attn_bias.detach(), self.budget, need_lse=True,
                dropout_p=self.dropout_p, seed=self.seed,
            )
        self.saved = (q.detach(), k.detach(), v.detach(), out.detach(), lse.detach(),
                      None if attn_bias is None else attn_bias.detach())
        self.has_bias = attn_bias is not None
        return out

    def grad(self, d_out):
        q, k, v, out, lse, attn_bias = self.saved
        batch, heads, q_len, _ = q.shape
        s_len = k.shape[2]
        d_out = to_dtype(d_out, v.dtype)
        # D_i = sum_d dO_id * O_id
        delta = (f32(d_out) * f32(out)).sum(dim=-1, keepdims=True)
        n_chunks = _num_chunks(batch, heads, q_len, s_len, self.budget)
        rows = math.ceil(q_len / n_chunks)
        dq_chunks, dbias_chunks = [], []
        dk = jt.zeros(k.shape, dtype="float32")
        dv = jt.zeros(v.shape, dtype="float32")
        kt = k.transpose(0, 1, 3, 2)
        for start in range(0, q_len, rows):
            end = min(q_len, start + rows)
            logits = jt.matmul(f32(q[:, :, start:end]), f32(kt)) * self.scale
            bias = _chunk_bias(start, end, s_len, self.causal, self.kpm, attn_bias)
            if bias is not None:
                logits = logits + bias
            p = jt.exp(logits - lse[:, :, start:end])                     # fp32 [B,H,Lc,S]
            do = d_out[:, :, start:end]
            if self.dropout_p > 0.0:
                z = _dropout_keep(self.seed, batch, heads, start, end, s_len, self.dropout_p) * (
                    1.0 / (1.0 - self.dropout_p))
                p_used = p * z
            else:
                z, p_used = None, p
            dv = dv + f32(matmul(to_dtype(p_used, v.dtype).transpose(0, 1, 3, 2), do))
            dp = jt.matmul(f32(do), f32(v.transpose(0, 1, 3, 2)))
            if z is not None:
                dp = dp * z
            ds = p * (dp - delta[:, :, start:end])                         # dL/dlogits
            if self.has_bias:
                dbias_chunks.append(ds.sum(dim=1))                         # bias is shared across heads
            ds_c = to_dtype(ds * self.scale, q.dtype)
            dq_chunks.append(matmul(ds_c, k))
            dk = dk + f32(matmul(ds_c.transpose(0, 1, 3, 2), q[:, :, start:end]))
        dq = dq_chunks[0] if len(dq_chunks) == 1 else jt.concat(dq_chunks, dim=2)
        grads = [to_dtype(dq, q.dtype), to_dtype(dk, k.dtype), to_dtype(dv, v.dtype)]
        if self.has_bias:
            db = dbias_chunks[0] if len(dbias_chunks) == 1 else jt.concat(dbias_chunks, dim=1)
            grads.append(to_dtype(db, attn_bias.dtype))
        return tuple(grads)


def attention(
    q: jt.Var,
    k: jt.Var,
    v: jt.Var,
    scale: Optional[float] = None,
    causal: bool = False,
    key_padding_mask: Optional[jt.Var] = None,
    attn_bias: Optional[jt.Var] = None,
    dropout_p: float = 0.0,
    training: bool = False,
    budget_elems: int = 1 << 28,
) -> jt.Var:
    """Scaled dot-product attention, ``q [B,H,L,D]``, ``k/v [B,H,S,D]``.

    * ``key_padding_mask``: ``[B, S]`` bool, True = masked key.
    * ``attn_bias``: ``[B, L, S]`` additive bias shared across heads (differentiable).
    * Logits and softmax in fp32, probabilities rounded to the value dtype for
      the P @ V product (as FlashAttention / memory-efficient SDPA do).
    * Query rows are processed in chunks of at most ``budget_elems`` logits.
    """
    scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    dropout_p = dropout_p if training else 0.0
    seed = 0
    if dropout_p > 0.0:
        seed = int(np.random.randint(0, 2**31 - 1))
    needs_grad = not jt.flags.no_grad and any(
        not t.is_stop_grad() for t in (q, k, v, attn_bias) if t is not None
    )
    if not needs_grad:
        out, _ = _attention_forward(q, k, v, scale, causal, key_padding_mask, attn_bias, budget_elems, False,
                                    dropout_p=dropout_p, seed=seed)
        return out
    fn = _MemoryEfficientAttention(scale, causal, key_padding_mask, budget_elems, dropout_p, seed)
    if attn_bias is None:
        return fn(q, k, v)
    return fn(q, k, v, attn_bias)
