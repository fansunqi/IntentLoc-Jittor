"""Tests for the optimizer and the training-loop helpers (no GPU needed for most)."""

import numpy as np
import jittor as jt

from intentloc_jt.optim import AdamW
from intentloc_jt.trainer import group_by_length_indices, is_no_decay, lr_lambda

jt.flags.use_cuda = jt.has_cuda


def _ref_adamw(w, grads, lr, betas, eps, wd):
    """torch.optim.AdamW update, in float64, no bias-correction surprises."""
    b1, b2 = betas
    m, v = np.zeros_like(w), np.zeros_like(w)
    for t, g in enumerate(grads, 1):
        w = w * (1 - lr * wd)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        denom = np.sqrt(v) / np.sqrt(1 - b2 ** t) + eps
        w = w - (lr / (1 - b1 ** t)) * m / denom
    return w


def test_adamw_matches_reference():
    rng = np.random.default_rng(0)
    w0 = rng.standard_normal((4, 3)).astype(np.float32)
    _, grads = zip(*[(None, rng.standard_normal((4, 3)).astype(np.float32)) for _ in range(5)])
    p = jt.array(w0.copy())                       # fp32: master weights start exactly at w0
    opt = AdamW([{"params": [p], "lr": 1e-2, "weight_decay": 0.1}], lr=1e-2, weight_decay=0.1, shard=False)
    for g in grads:
        opt.zero_grad()
        opt.param_groups[0]["grads"] = [jt.array(g)]
        opt.step()
    ref = _ref_adamw(w0.astype(np.float64), [g.astype(np.float64) for g in grads], 1e-2, (0.9, 0.999), 1e-8, 0.1)
    master = opt.param_groups[0]["master"][0].numpy()
    assert np.abs(master - ref).max() < 1e-6, np.abs(master - ref).max()
    assert np.array_equal(p.numpy(), master)      # fp32 parameter: the master itself


def test_adamw_bf16_copy():
    """With a bf16 model the parameter (used in the forward pass) is a bf16 copy of the fp32 master."""
    rng = np.random.default_rng(2)
    w0 = rng.standard_normal((8, 4)).astype(np.float32)
    p = jt.array(w0.copy()).cast("bfloat16")
    opt = AdamW([{"params": [p], "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2, shard=False)
    for _ in range(3):
        opt.zero_grad()
        opt.param_groups[0]["grads"] = [jt.array(rng.standard_normal((8, 4)).astype(np.float32))]
        opt.step()
    master = opt.param_groups[0]["master"][0].numpy()
    assert abs(p.float32().numpy() - master).max() <= 0.004 * np.abs(master).max() + 1e-40


def test_adamw_state_roundtrip():
    rng = np.random.default_rng(1)
    p = jt.array(rng.standard_normal((3, 2)).astype(np.float32))
    opt = AdamW([{"params": [p], "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2, shard=False)
    opt.zero_grad()
    opt.param_groups[0]["grads"] = [jt.ones((3, 2))]
    opt.step()
    state = opt.state_dict()
    q = jt.array(rng.standard_normal((3, 2)).astype(np.float32))
    opt2 = AdamW([{"params": [q], "lr": 1e-2, "weight_decay": 0.0}], lr=1e-2, shard=False)
    opt2.load_state_dict(state)
    assert opt2.n_step == opt.n_step == 1
    assert np.array_equal(opt2.param_groups[0]["exp_avg"][0].numpy(), opt.param_groups[0]["exp_avg"][0].numpy())
    assert np.array_equal(opt2.param_groups[0]["master"][0].numpy(), opt.param_groups[0]["master"][0].numpy())


def test_clip_grad_norm():
    p = jt.zeros((4,))
    opt = AdamW([{"params": [p], "lr": 0.1, "weight_decay": 0.0}], lr=0.1, shard=False)
    opt.param_groups[0]["grads"] = [jt.array(np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32))]
    norm = opt.clip_grad_norm(1.0)
    assert abs(norm.item() - 5.0) < 1e-5
    g = opt.param_groups[0]["grads"][0].numpy()
    assert abs(np.linalg.norm(g) - 1.0) < 1e-6


def test_lr_schedules():
    assert abs(lr_lambda(0, 100, 10, "linear") - 0.0) < 1e-9
    assert abs(lr_lambda(10, 100, 10, "linear") - 1.0) < 1e-9
    assert abs(lr_lambda(100, 100, 10, "linear") - 0.0) < 1e-9
    assert abs(lr_lambda(55, 100, 10, "cosine") - 0.5) < 1e-9
    assert abs(lr_lambda(5, 100, 10, "cosine") - 0.5) < 1e-9      # warmup


def test_group_by_length():
    lengths = list(range(20))
    order = group_by_length_indices(lengths, batch_size=4, generator=__import__("random").Random(0))
    assert sorted(order) == list(range(20))
    batches = [order[i: i + 4] for i in range(0, 20, 4)]
    for b in batches:  # similar lengths inside a batch
        assert max(lengths[i] for i in b) - min(lengths[i] for i in b) <= 15


def test_no_decay_flags():
    assert is_no_decay("model.layers.0.input_layernorm.weight")
    assert is_no_decay("intentloc_head.encoder.layers.1.attn_norm.weight")
    assert is_no_decay("visual.merger.ln_q.weight")
    assert is_no_decay("model.layers.3.self_attn.q_proj.bias")
    assert not is_no_decay("model.layers.3.self_attn.q_proj.weight")
    assert not is_no_decay("intentloc_head.decoder.layers.0.crosshair.fc1.weight")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
