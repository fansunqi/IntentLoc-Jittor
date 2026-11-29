"""Jittor op tests: python -m pytest tests/test_ops.py (needs a GPU or runs on CPU)."""

import numpy as np
import jittor as jt

from intentloc_jt import ops

jt.flags.use_cuda = jt.has_cuda


def _naive(q, k, v, scale, causal, kpm, bias, keep=None):
    logits = jt.matmul(q, k.transpose(0, 1, 3, 2)) * scale
    L, S = q.shape[2], k.shape[2]
    if bias is not None:
        logits = logits + bias.unsqueeze(1)
    if causal:
        tri = np.triu(np.ones((L, S), dtype=bool), 1)
        logits = logits + jt.array(np.where(tri, ops.NEG_INF, 0.0).astype(np.float32))
    if kpm is not None:
        logits = logits + jt.where(kpm, jt.float32(ops.NEG_INF), jt.float32(0.0)).reshape(kpm.shape[0], 1, 1, S)
    p = jt.nn.softmax(logits, dim=-1)
    if keep is not None:
        p = p * keep
    return jt.matmul(p, v)


def _case(causal, use_kpm, use_bias, budget, dropout=0.0, seed=0):
    rng = np.random.default_rng(0)
    B, H, L, S, D = 2, 3, 37, 37 if causal else 53, 16
    q = jt.array(rng.standard_normal((B, H, L, D)).astype(np.float32))
    k = jt.array(rng.standard_normal((B, H, S, D)).astype(np.float32))
    v = jt.array(rng.standard_normal((B, H, S, D)).astype(np.float32))
    bias = jt.array(rng.standard_normal((B, L, S)).astype(np.float32)) if use_bias else None
    kpm = None
    if use_kpm:
        m = np.zeros((B, S), dtype=bool)
        m[1, S - 7:] = True
        kpm = jt.array(m)
    g = jt.array(rng.standard_normal((B, H, L, D)).astype(np.float32))
    scale = D ** -0.5

    keep = None
    if dropout > 0:
        keep = ops._dropout_keep(seed, B, H, 0, L, S, dropout) * (1.0 / (1.0 - dropout))
    ref = _naive(q, k, v, scale, causal, kpm, bias, keep)
    inputs = [q, k, v] + ([bias] if use_bias else [])
    ref_grads = jt.grad((ref * g).sum(), inputs)

    fn = ops._MemoryEfficientAttention(scale, causal, kpm, budget, dropout, seed)
    out = fn(*inputs)
    grads = jt.grad((out * g).sum(), inputs)
    assert np.abs(out.numpy() - ref.numpy()).max() < 1e-4
    for a, b in zip(grads, ref_grads):
        assert np.abs(a.numpy() - b.numpy()).max() < 1e-3, np.abs(a.numpy() - b.numpy()).max()


def test_attention_plain():
    _case(False, False, False, budget=1 << 28)


def test_attention_chunked_causal_padding():
    _case(True, True, False, budget=3 * 2 * 37 * 5)   # forces several query chunks


def test_attention_bias_chunked():
    _case(False, True, True, budget=2 * 3 * 53 * 4)


def test_attention_dropout():
    _case(False, True, True, budget=2 * 3 * 53 * 4, dropout=0.3, seed=1234)


def test_dropout_rate():
    keep = ops._dropout_keep(7, 4, 8, 0, 256, 512, 0.1).numpy()
    assert abs(keep.mean() - 0.9) < 0.005


def test_numerics_match_fp32_compute():
    rng = np.random.default_rng(1)
    x = jt.array(rng.standard_normal((4, 64)).astype(np.float32)).bfloat16()
    w = jt.array(rng.standard_normal(64).astype(np.float32)).bfloat16()
    b = jt.array(rng.standard_normal(64).astype(np.float32)).bfloat16()
    xf = x.float32().numpy()
    mean = xf.mean(-1, keepdims=True)
    ref = (xf - mean) / np.sqrt(xf.var(-1, keepdims=True) + 1e-5) * w.float32().numpy() + b.float32().numpy()
    out = ops.layer_norm(x, w, b).float32().numpy()
    assert np.abs(out - ref).max() <= np.abs(ref).max() * 2 ** -8
    sm = ops.softmax(x, dim=-1).float32().numpy()
    e = np.exp(xf - xf.max(-1, keepdims=True))
    assert np.abs(sm - e / e.sum(-1, keepdims=True)).max() < 2 ** -8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
