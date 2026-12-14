"""Lightweight tests (Jittor port of the original tests/test_intentloc_head.py, plus checkpoint I/O).

    python -m pytest tests/   (or python tests/test_intentloc_head.py)
"""

import os
import re
import tempfile

import jittor as jt
import numpy as np

from intentloc_jt import ops
from intentloc_jt.checkpoint import iter_checkpoint, round_to_bf16, save_sharded
from intentloc_jt.inference import select_regions
from intentloc_jt.modeling_intentloc import (
    LEGACY_KEY_MAPPING,
    IntentLocHead,
    gaussian_patch_distribution,
    patch_centers_for_grid,
)

jt.flags.use_cuda = jt.has_cuda


def _tiny_head(**kwargs):
    return IntentLocHead(d_model=32, num_layers=3, num_heads=4, dropout=0.0, seed=0, **kwargs)


def _inputs(batch=2, n_h=4, n_w=5, n_q=1):
    n = n_h * n_w
    rng = np.random.default_rng(0)
    labels = np.zeros((batch, n_q, n), dtype=np.float32)
    labels[:, :, 6:8] = 1.0
    centers = np.broadcast_to(patch_centers_for_grid(n_h, n_w), (batch, n, 2)).copy()
    return dict(
        raw_visual=jt.array(rng.standard_normal((batch, n, 32)).astype(np.float32)),
        contextual_visual=jt.array(rng.standard_normal((batch, n, 32)).astype(np.float32)),
        query=jt.array(rng.standard_normal((batch, n_q, 32)).astype(np.float32)),
        patch_centers=jt.array(centers),
        patch_labels=jt.array(labels),
    )


def test_forward_shapes_and_losses():
    out = _tiny_head()(**_inputs())
    assert tuple(out.patch_probs.shape) == (2, 1, 20)
    assert np.allclose(out.patch_probs.sum(-1).numpy(), 1.0, atol=1e-6)
    assert len(out.crosshairs) == 3 and tuple(out.crosshairs[0].shape) == (2, 1, 2)
    assert np.isfinite(out.patch_loss.item()) and np.isfinite(out.crosshair_loss.item())


def test_initialization_matches_paper():
    head = _tiny_head()
    out = head(**_inputs())
    for crosshair in out.crosshairs:  # zero-initialized f_l -> screen center
        assert np.allclose(crosshair.numpy(), 0.5)
    assert np.allclose(head.readout.head_weights.numpy(), 0.25)  # uniform omega
    assert head.fusion_gate.rho.item() == 0.5
    last = head.decoder.layers[-1]  # the last decoder layer only produces DCAR logits
    assert last.cross_attn.out_proj is None and not hasattr(last, "ffn")


def test_gradients_reach_all_parameters():
    head = _tiny_head()
    out = head(**_inputs())
    names, params = zip(*head.named_parameters())
    grads = jt.grad(out.patch_loss + 0.2 * out.crosshair_loss, list(params))
    dead = [n for n, g in zip(names, grads) if not np.any(g.numpy())]
    # zero-initialized crosshair output layers block gradients to fc1 at init (as in PyTorch)
    assert all("crosshair.fc1" in n for n in dead), dead


def test_vanilla_cross_attention_ablation():
    head = _tiny_head(use_crosshair=False, use_dual_visual_fusion=False)
    inputs = _inputs()
    inputs.pop("contextual_visual")
    out = head(**inputs)
    assert out.crosshairs == [] and out.crosshair_loss is None


def test_legacy_key_mapping():
    def rename(key):
        for pattern, repl in LEGACY_KEY_MAPPING.items():
            new, n = re.subn(pattern, repl, key)
            if n:
                return new
        return key

    p = "multi_patch_pointer_head."
    assert rename(p + "visual_gate") == "intentloc_head.fusion_gate.gate_logit"
    assert rename(p + "output_head_logits") == "intentloc_head.readout.head_mixing_logits"
    assert rename(p + "enc_attn.1.in_proj_weight") == "intentloc_head.encoder.layers.1.self_attn.in_proj_weight"
    assert rename(p + "dec_ffn.0.3.bias") == "intentloc_head.decoder.layers.0.ffn.fc2.bias"
    assert rename(p + "ref_head.2.2.weight") == "intentloc_head.decoder.layers.2.crosshair.fc2.weight"
    assert rename(p + "spatial_scale.3") == "intentloc_head.decoder.layers.3.crosshair.spatial_scale"
    assert rename("model.layers.0.mlp.up_proj.weight") == "model.layers.0.mlp.up_proj.weight"
    head_keys = {n for n, _ in _tiny_head().named_parameters()}
    legacy = [p + "visual_gate", p + "output_head_logits", p + "enc_final_norm.weight", p + "ref_head.0.0.bias"]
    assert all(rename(k).removeprefix("intentloc_head.") in head_keys for k in legacy)


def test_select_regions():
    probs = np.zeros(4 * 5, dtype=np.float32)
    probs[[6, 7]] = [0.5, 0.3]   # component A (mean 0.4)
    probs[19] = 0.2              # component B
    points, scores = select_regions(probs, n_width=5, n_height=4, activation_threshold=0.3)
    assert len(points) == 2 and scores[0] > scores[1]
    x, y = points[0]
    assert abs(y - 1.5 / 4) < 1e-6 and 1.5 / 5 < x < 2.5 / 5


def test_checkpoint_roundtrip_bf16_and_scalars():
    rng = np.random.default_rng(0)
    tensors = {
        "a.weight": (round_to_bf16(rng.standard_normal((3, 4)).astype(np.float32)), "BF16"),
        "a.gate_logit": (round_to_bf16(np.asarray(0.4629, dtype=np.float32)), "BF16"),  # 0-dim bf16
        "b.bias": (rng.standard_normal(5).astype(np.float32), "F32"),
    }
    with tempfile.TemporaryDirectory() as d:
        save_sharded(((k, v, t) for k, (v, t) in tensors.items()), d, max_shard_bytes=40)
        assert len([f for f in os.listdir(d) if f.endswith(".safetensors")]) > 1
        loaded = {n: (a, t) for n, a, t in iter_checkpoint(d)}
    for k, (v, t) in tensors.items():
        assert loaded[k][1] == t and loaded[k][0].shape == v.shape and np.array_equal(loaded[k][0], v)


def test_gaussian_target_distribution():
    n_h, n_w = 4, 5
    centers = jt.array(patch_centers_for_grid(n_h, n_w)).unsqueeze(0)
    point = jt.array(np.asarray([[[(1 + 0.5) / n_w, (2 + 0.5) / n_h]]], dtype=np.float32))
    target = gaussian_patch_distribution(point, centers, [(n_h, n_w)], sigma=1.0)
    assert tuple(target.shape) == (1, 1, n_h * n_w)
    assert np.allclose(target.sum(-1).numpy(), 1.0, atol=1e-6)
    assert int(target.numpy().argmax()) == 2 * n_w + 1       # peak on the annotated patch
    # A larger sigma spreads the mass out.
    wide = gaussian_patch_distribution(point, centers, [(n_h, n_w)], sigma=4.0)
    assert wide.numpy().max() < target.numpy().max()


def test_head_with_gaussian_target():
    head = _tiny_head(target_distribution="gaussian", gaussian_sigma=1.0)
    inputs = _inputs()
    inputs["points"] = jt.array(np.asarray([[[0.3, 0.6]], [[0.7, 0.2]]], dtype=np.float32))
    inputs["grid_sizes"] = [(4, 5), (4, 5)]
    out = head(**inputs)
    assert np.isfinite(out.patch_loss.item()) and np.isfinite(out.crosshair_loss.item())
    names, params = zip(*head.named_parameters())
    grads = jt.grad(out.patch_loss + 0.2 * out.crosshair_loss, list(params))
    dead = [n for n, g in zip(names, grads) if not np.any(g.numpy())]
    # As in the uniform case, the zero-initialized crosshair output blocks fc1 at init.
    assert all("crosshair.fc1" in n for n in dead), dead


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
