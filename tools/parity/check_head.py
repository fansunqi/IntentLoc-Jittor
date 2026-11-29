"""Compare the Jittor IntentLoc head with a PyTorch reference dump (see torch_ref_head.py).

    PYTHONPATH=src python tools/parity/check_head.py --ref /tmp/head_ref
"""

import argparse
import glob
import os
import sys

import jittor as jt
import numpy as np

from intentloc_jt import ops
from intentloc_jt.modeling_intentloc import IntentLocHead


def rel_err(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def check(path, tol):
    ref = dict(np.load(path))
    meta = {k[5:]: ref[k].item() for k in ref if k.startswith("meta/")}
    dtype = meta["dtype"]
    head = IntentLocHead(d_model=meta["d_model"], num_layers=meta["num_layers"], num_heads=meta["num_heads"],
                         dropout=0.0, use_dual_visual_fusion=meta["use_dual"], use_crosshair=meta["use_crosshair"],
                         dtype=dtype)
    params = dict(head.named_parameters())
    ref_params = {k[6:]: v for k, v in ref.items() if k.startswith("param/")}
    assert set(params) == set(ref_params), (set(params) ^ set(ref_params))
    for n, v in ref_params.items():
        params[n].update(jt.array(v.reshape(params[n].shape).astype(np.float32)).cast(dtype))
    head.train()  # dropout is 0, so train == eval numerically; exercise the training paths

    def inp(name, cast=True):
        v = ref.get(f"input/{name}")
        if v is None:
            return None
        if v.dtype == bool:
            return jt.array(v)
        x = jt.array(v.astype(np.float32))
        return x.cast(dtype) if cast else x

    inputs = dict(
        raw_visual=inp("raw_visual"),
        query=inp("query"),
        contextual_visual=inp("contextual_visual"),
        patch_centers=inp("patch_centers"),
        visual_padding_mask=inp("visual_padding_mask"),
        query_padding_mask=inp("query_padding_mask"),
        patch_labels=inp("patch_labels"),
        sample_mask=inp("sample_mask"),
    )
    out = head(**inputs)
    loss = out.patch_loss + (0.2 * out.crosshair_loss if out.crosshair_loss is not None else 0.0)
    diff_inputs = [k for k in ("raw_visual", "query", "contextual_visual") if inputs[k] is not None]
    names = list(params)
    grads = jt.grad(loss, [params[n] for n in names] + [inputs[k] for k in diff_inputs])

    report = {}
    report["patch_loss"] = rel_err(out.patch_loss.item(), ref["out/patch_loss"])
    if out.crosshair_loss is not None:
        report["crosshair_loss"] = rel_err(out.crosshair_loss.item(), ref["out/crosshair_loss"])
    vis_pad = ref["input/visual_padding_mask"]
    valid = ~vis_pad[:, None, :] & ~ref["input/query_padding_mask"][:, :, None]
    report["patch_probs"] = rel_err(ops.f32(out.patch_probs).numpy()[valid], ref["out/patch_probs"][valid])
    report["patch_logits"] = rel_err(ops.f32(out.patch_logits).numpy()[valid], ref["out/patch_logits"][valid])
    for l, c in enumerate(out.crosshairs):
        report[f"crosshair_{l}"] = rel_err(ops.f32(c).numpy(), ref[f"out/crosshair_{l}"])
    worst_grad = ("", 0.0)
    for n, g in zip(names, grads[: len(names)]):
        e = rel_err(ops.f32(g).numpy().reshape(ref[f"grad/{n}"].shape), ref[f"grad/{n}"])
        if e > worst_grad[1]:
            worst_grad = (n, e)
    report[f"grad(param, worst={worst_grad[0]})"] = worst_grad[1]
    for k, g in zip(diff_inputs, grads[len(names):]):
        report[f"grad({k})"] = rel_err(ops.f32(g).numpy(), ref[f"grad_input/{k}"])
    if "oracle/patch_loss" not in ref:
        ok = all(v <= tol for v in report.values())
        print(f"== {os.path.basename(path)} [{dtype}] {'OK' if ok else 'FAIL'} (max rel err vs torch, tol {tol:g})")
        for k, v in report.items():
            print(f"   {k:60s} {v:.3e}")
        return ok

    # Both implementations vs the fp64 oracle (same weights / inputs).
    # Jittor must be as close to the oracle as PyTorch is (within `tol` x).
    jt_vals = {"patch_loss": out.patch_loss.item(), "patch_probs": ops.f32(out.patch_probs).numpy()[valid],
               "patch_logits": ops.f32(out.patch_logits).numpy()[valid]}
    th_vals = {"patch_loss": ref["out/patch_loss"], "patch_probs": ref["out/patch_probs"][valid],
               "patch_logits": ref["out/patch_logits"][valid]}
    or_vals = {"patch_loss": ref["oracle/patch_loss"], "patch_probs": ref["oracle/patch_probs"][valid],
               "patch_logits": ref["oracle/patch_logits"][valid]}
    if out.crosshair_loss is not None:
        jt_vals["crosshair_loss"], th_vals["crosshair_loss"] = out.crosshair_loss.item(), ref["out/crosshair_loss"]
        or_vals["crosshair_loss"] = ref["oracle/crosshair_loss"]
    for l, c in enumerate(out.crosshairs):
        jt_vals[f"crosshair_{l}"], th_vals[f"crosshair_{l}"] = ops.f32(c).numpy(), ref[f"out/crosshair_{l}"]
        or_vals[f"crosshair_{l}"] = ref[f"oracle/crosshair_{l}"]
    for n, g in zip(names, grads[: len(names)]):
        key = f"grad/{n}"
        jt_vals[key] = ops.f32(g).numpy().reshape(ref[key].shape)
        th_vals[key], or_vals[key] = ref[key], ref[f"oracle_grad/{n}"]
    for k, g in zip(diff_inputs, grads[len(names):]):
        key = f"grad_input/{k}"
        jt_vals[key], th_vals[key], or_vals[key] = ops.f32(g).numpy(), ref[key], ref[f"oracle_grad_input/{k}"]
    # Errors below `floor` (relative to the tensor's max) are rounding-level: ~1 bf16 ulp / ~100 fp32 ulps.
    floor = 4e-3 if dtype != "float32" else 1e-5
    ok, rows = True, []
    for k in jt_vals:
        e_jt, e_th = rel_err(jt_vals[k], or_vals[k]), rel_err(th_vals[k], or_vals[k])
        good = e_jt <= tol * max(e_th, floor)
        ok &= good
        rows.append((k, e_jt, e_th, good))
    print(f"== {os.path.basename(path)} [{dtype}] {'OK' if ok else 'FAIL'} "
          f"(max rel err vs fp64 oracle: jittor <= {tol:g} x torch)")
    rows.sort(key=lambda r: -r[1] / max(r[2], floor))
    for k, e_jt, e_th, good in rows[:12]:
        print(f"   {k:60s} jittor {e_jt:.3e}   torch {e_th:.3e}  {'' if good else '<-- FAIL'}")
    print(f"   ... ({len(rows)} tensors compared)")
    gkeys = [k for k in jt_vals if k.startswith("grad/")]
    cat = lambda d: np.concatenate([np.ravel(d[k]) for k in gkeys]).astype(np.float64)
    o = cat(or_vals)
    g_jt = np.linalg.norm(cat(jt_vals) - o) / np.linalg.norm(o)
    g_th = np.linalg.norm(cat(th_vals) - o) / np.linalg.norm(o)
    print(f"   all parameter gradients (norm-relative)                     jittor {g_jt:.3e}   torch {g_th:.3e}")
    ok &= g_jt <= tol * max(g_th, floor)
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--tol", type=float, default=3.0,
                        help="Jittor's error vs the fp64 oracle must be <= tol x PyTorch's error (errors below ~1 ulp of the dtype always pass).")
    args = parser.parse_args()
    jt.flags.use_cuda = jt.has_cuda
    jt.flags.use_tensorcore = 0
    ok = True
    for path in sorted(glob.glob(os.path.join(args.ref, "*.npz"))):
        ok &= check(path, args.tol)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
