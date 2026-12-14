"""Compare the Jittor IntentLoc-Embodied (REG) path with the reference of torch_ref_reg.py.

    PYTHONPATH=src python tools/parity/check_reg.py --fixture /tmp/parity/reg_fixture \
        --model /tmp/parity/model_ref/tiny_model --ref /tmp/parity/reg_ref.npz

Checks (1) the REG data pipeline (token ids, labels, pixel values, polygon patch
labels and target points), and (2) losses and the gradient of every parameter for
both target distributions, judged against the fp64 PyTorch run.
"""

import argparse
import os
import sys
import types

import jittor as jt
import numpy as np

from intentloc_jt import ops
from intentloc_jt.dataset import DataCollator
from intentloc_jt.embodied_dataset import EmbodiedREGDataset
from intentloc_jt.modeling_intentloc import IntentLocForConditionalGeneration


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def norm_rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--tol", type=float, default=3.0)
    args = parser.parse_args()
    jt.flags.use_cuda = jt.has_cuda
    jt.flags.use_tensorcore = 0
    ref = dict(np.load(args.ref))

    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, model_max_length=4096, padding_side="right")
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=3136, max_pixels=200704)
    processor.tokenizer = tokenizer
    data_args = types.SimpleNamespace(min_pixels=3136, max_pixels=200704, max_conv_turns=10)

    print("== REG data pipeline")
    ds = EmbodiedREGDataset(os.path.join(args.fixture, "data.yaml"), tokenizer, processor, data_args)
    batch = DataCollator(tokenizer)([ds[i] for i in range(len(ds))])
    ok = True
    for key in ("input_ids", "labels", "attention_mask", "pixel_values", "image_grid_thw"):
        got = np.asarray(batch[key])
        same = np.array_equal(got, ref[f"batch/{key}"].astype(got.dtype))
        ok &= same
        print(f"   batch/{key:20s} {'identical' if same else 'DIFFERENT':>10s} {got.shape}")
    for i, (pl, pt) in enumerate(zip(batch["patch_labels"], batch["points"])):
        same_l = np.array_equal(np.asarray(pl), ref[f"batch/patch_labels/{i}"])
        same_p = np.array_equal(np.asarray(pt), ref[f"batch/points/{i}"])
        ok &= same_l and same_p
        print(f"   sample {i}: patch_labels {'identical' if same_l else 'DIFFERENT'} "
              f"(polygon covers {np.asarray(pl).sum():.0f} patches), "
              f"points {'identical' if same_p else 'DIFFERENT'} {np.asarray(pt).ravel().round(4).tolist()}")

    for target in ("uniform", "gaussian"):
        model = IntentLocForConditionalGeneration.from_pretrained(args.model, dtype="float32", verbose=False)
        model.intentloc_head.target_distribution = target
        model.intentloc_head.gaussian_sigma = 1.5
        model.set_loss_weights(lm=1.0, patch=0.5, crosshair=0.1)
        model.train()
        out = model(**batch)
        names = [n for n, _ in model.named_parameters()]
        grads = jt.grad(out.loss, [p for _, p in model.named_parameters()])
        rows = []
        for key in ("loss", "lm_loss", "patch_loss", "crosshair_loss"):
            o = ref[f"{target}/fp64/{key}"]
            rows.append((key, rel(out[key].item(), o), rel(ref[f'{target}/fp32/{key}'], o)))
        gnames = [n for n in names if f"{target}/fp64/grad/{n}" in ref]
        gmap = {n: ops.f32(g).numpy() for n, g in zip(names, grads)}
        for n in gnames:
            o = ref[f"{target}/fp64/grad/{n}"]
            rows.append((f"grad/{n}", rel(gmap[n].reshape(o.shape), o), rel(ref[f"{target}/fp32/grad/{n}"], o)))
        scalars = {f"grad/{n}" for n in gnames if gmap[n].size == 1}
        for name, e_jt, e_th in rows:
            if name in scalars:
                ok &= e_jt <= 1e-3                       # sums with heavy cancellation
            else:
                ok &= e_jt <= args.tol * max(e_th, 1e-5)
        cat = lambda f: np.concatenate([np.ravel(f(n)) for n in gnames])
        o = cat(lambda n: ref[f"{target}/fp64/grad/{n}"])
        g_jt = norm_rel(cat(lambda n: gmap[n]), o)
        g_th = norm_rel(cat(lambda n: ref[f"{target}/fp32/grad/{n}"]), o)
        ok &= g_jt <= args.tol * max(g_th, 1e-5)
        print(f"== target_distribution={target} (error vs fp64 oracle; jittor <= {args.tol:g} x torch)")
        for name, e_jt, e_th in rows[:4]:
            print(f"   {name:56s} jittor {e_jt:.3e}   torch {e_th:.3e}")
        worst = sorted([r for r in rows if r[0].startswith("grad/") and r[0] not in scalars],
                       key=lambda r: -r[1] / max(r[2], 1e-5))[:3]
        for name, e_jt, e_th in worst:
            print(f"   {name:56s} jittor {e_jt:.3e}   torch {e_th:.3e}")
        print(f"   {'all ' + str(len(gnames)) + ' parameter gradients (norm-relative)':56s} "
              f"jittor {g_jt:.3e}   torch {g_th:.3e}")
        del model

    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
