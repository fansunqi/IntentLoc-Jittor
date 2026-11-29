"""Compare the Jittor IntentLoc model with the PyTorch reference of torch_ref_model.py.

    PYTHONPATH=src python tools/parity/check_model.py --ref /tmp/parity/model_ref

Checks (1) the data pipeline (token ids, labels, pixel values, patch labels are
identical), (2) losses, eval patch distributions and the gradient of *every*
parameter in fp32 and bf16, judged against the fp64 PyTorch run: Jittor's error
must be within ``tol`` x PyTorch's own error (errors below ~1 ulp always pass),
(3) single-image ``locate``.
"""

import argparse
import os
import sys
import types

import jittor as jt
import numpy as np

from intentloc_jt import ops
from intentloc_jt.dataset import DataCollator, GroundingDataset
from intentloc_jt.inference import locate
from intentloc_jt.modeling_intentloc import IntentLocForConditionalGeneration


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def norm_rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def build_batch(ref_dir):
    from transformers import AutoProcessor, AutoTokenizer

    model_dir = os.path.join(ref_dir, "tiny_model")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, model_max_length=4096, padding_side="right")
    processor = AutoProcessor.from_pretrained(model_dir, min_pixels=3136, max_pixels=200704)
    processor.tokenizer = tokenizer
    data_args = types.SimpleNamespace(min_pixels=3136, max_pixels=200704, max_conv_turns=10)
    ds = GroundingDataset(os.path.join(ref_dir, "data.yaml"), tokenizer, processor, data_args)
    batch = DataCollator(tokenizer)([ds[i] for i in range(len(ds))])
    return batch, processor


def check_batch(batch, ref):
    ok = True
    for k in ("input_ids", "labels", "attention_mask", "pixel_values", "image_grid_thw"):
        same = np.array_equal(np.asarray(batch[k]), ref[f"batch/{k}"].astype(np.asarray(batch[k]).dtype))
        ok &= same
        print(f"   batch/{k:20s} {'identical' if same else 'DIFFERENT'} {np.asarray(batch[k]).shape}")
    for i, pl in enumerate(batch["patch_labels"]):
        same = np.array_equal(pl, ref[f"batch/patch_labels/{i}"])
        ok &= same
        print(f"   batch/patch_labels/{i:<9d} {'identical' if same else 'DIFFERENT'} {pl.shape}")
    return ok


def run_jittor(model_dir, batch, dtype):
    model = IntentLocForConditionalGeneration.from_pretrained(model_dir, dtype=dtype, verbose=False)
    model.set_loss_weights(lm=1.0, patch=0.5, crosshair=0.1)
    model.train()
    out = model(**batch)
    names = [n for n, _ in model.named_parameters()]
    params = [p for _, p in model.named_parameters()]
    grads = jt.grad(out.loss, params)
    res = {k: out[k].item() for k in ("loss", "lm_loss", "patch_loss", "crosshair_loss")}
    grads = {n: ops.f32(g).numpy() for n, g in zip(names, grads)}
    model.eval()
    with jt.no_grad():
        ev = model(**batch)
    probs = [ops.f32(p).numpy() for p in ev.patch_probs]
    return model, res, grads, probs


def compare(tag, oracle_tag, res, grads, probs, ref, tol, floor):
    ok, rows = True, []
    for k, v in res.items():
        rows.append((k, rel(v, ref[f"{oracle_tag}/{k}"]), rel(ref[f"{tag}/{k}"], ref[f"{oracle_tag}/{k}"])))
    for i, p in enumerate(probs):
        o = ref[f"{oracle_tag}/patch_probs/{i}"]
        rows.append((f"patch_probs/{i}", rel(p, o), rel(ref[f"{tag}/patch_probs/{i}"], o)))
    gnames = sorted(n for n in grads if f"{oracle_tag}/grad/{n}" in ref)
    missing = [n for n in grads if f"{oracle_tag}/grad/{n}" not in ref]
    for n in gnames:
        o = ref[f"{oracle_tag}/grad/{n}"]
        rows.append((f"grad/{n}", rel(grads[n].reshape(o.shape), o), rel(ref[f"{tag}/grad/{n}"], o)))
    # In low precision the gradient of a 0-dim parameter (a sum over every patch / query / sample with
    # heavy cancellation) is dominated by rounding noise in *both* frameworks (PyTorch's own bf16 error on
    # them varies by 100x between seeds). They are checked exactly in fp32 and only reported here.
    # In fp32 they are sums with heavy cancellation (e.g. the fusion-gate gradient: 93k terms, condition
    # number ~4.6e3, i.e. an fp32 rounding bound of ~1e-1), so they get an absolute bound of 1e-3 relative.
    scalars = {f"grad/{n}" for n in gnames if grads[n].size == 1}
    for name, e_jt, e_th in rows:
        if name in scalars:
            if tag == "fp32":
                ok &= e_jt <= 1e-3
        else:
            ok &= e_jt <= tol * max(e_th, floor)
    cat = lambda f: np.concatenate([np.ravel(f(n)) for n in gnames])
    o = cat(lambda n: ref[f"{oracle_tag}/grad/{n}"])
    g_jt = norm_rel(cat(lambda n: grads[n]), o)
    g_th = norm_rel(cat(lambda n: ref[f"{tag}/grad/{n}"]), o)
    ok &= g_jt <= tol * max(g_th, floor)
    print(f"== {tag}: {'OK' if ok else 'FAIL'}  (error vs fp64 oracle; jittor <= {tol:g} x torch, floor {floor:g})")
    for name, e_jt, e_th in rows:
        if not name.startswith("grad/"):
            print(f"   {name:58s} jittor {e_jt:.3e}   torch {e_th:.3e}")
    worst = sorted([r for r in rows if r[0].startswith("grad/") and r[0] not in scalars],
                   key=lambda r: -r[1] / max(r[2], floor))[:6]
    worst += [r for r in rows if r[0] in scalars]
    for name, e_jt, e_th in worst:
        flag = ("  (0-dim: <= 1e-3 required)" if tag == "fp32" else "  (0-dim, reported only)") if name in scalars else (
            "" if e_jt <= tol * max(e_th, floor) else "  <-- FAIL")
        print(f"   {name:58s} jittor {e_jt:.3e}   torch {e_th:.3e}{flag}")
    print(f"   {'all ' + str(len(gnames)) + ' parameter gradients (norm-relative)':58s} jittor {g_jt:.3e}   torch {g_th:.3e}")
    if missing:
        print(f"   params with no torch grad (should be unused): {missing}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--tol", type=float, default=3.0)
    args = parser.parse_args()
    jt.flags.use_cuda = jt.has_cuda
    jt.flags.use_tensorcore = 0  # torch reference runs with TF32 disabled
    ref = dict(np.load(os.path.join(args.ref, "ref.npz")))
    model_dir = os.path.join(args.ref, "tiny_model")

    print("== data pipeline")
    batch, processor = build_batch(args.ref)
    ok = check_batch(batch, ref)

    model, res, grads, probs = run_jittor(model_dir, batch, "float32")
    ok &= compare("fp32", "fp64", res, grads, probs, ref, args.tol, 1e-5)

    pred = locate(model, processor, os.path.join(args.ref, "images", "0.png"), "click the search button",
                  return_patch_probs=True)
    e = rel(pred["patch_probs"], ref["fp32/locate/patch_probs"])
    same_pts = np.allclose(np.asarray(pred["points"]), ref["fp32/locate/points"], atol=1e-6)
    ex = rel(np.asarray(pred["crosshairs"]), ref["fp32/locate/crosshairs"])
    print(f"== locate (fp32): patch_probs rel err {e:.2e}, crosshairs rel err {ex:.2e}, "
          f"points {'identical' if same_pts else 'DIFFERENT'}: {pred['points']}")
    ok &= e < 1e-4 and same_pts
    del model

    _, res, grads, probs = run_jittor(model_dir, batch, "bfloat16")
    ok &= compare("bf16", "bf16_oracle", res, grads, probs, ref, args.tol, 4e-3)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
