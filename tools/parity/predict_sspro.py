"""Run ScreenSpot-Pro style inference with either implementation and dump per-sample predictions.

PyTorch (original repo, FlashAttention-2 as in its evaluation):
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../IntentLoc/src python tools/parity/predict_sspro.py --impl torch ...
Jittor:
    PYTHONPATH=src python tools/parity/predict_sspro.py --impl jittor ...

Both write ``<out>/<impl>.npz`` with patch distributions, crosshairs, top-k points, hits and timings,
compared by ``compare_sspro.py``.
"""

import argparse
import json
import os
import time

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=["torch", "jittor"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num", type=int, default=50)
    parser.add_argument("--stride", type=int, default=31, help="take every k-th example (covers all groups)")
    parser.add_argument("--attn", default="flash_attention_2", help="torch attention implementation")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--tag", default=None, help="output file name (default: the implementation name)")
    parser.add_argument("--resize_to_pixels", type=int, default=3200 * 1800)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.data_path, "annotations", "all.json")) as f:
        examples = json.load(f)[:: args.stride][: args.num]

    if args.impl == "torch":
        import torch

        from transformers import AutoProcessor

        from intentloc.inference import locate
        from intentloc.modeling_intentloc import IntentLocForConditionalGeneration

        # same as intentloc.inference.load_model, but with a selectable dtype (that one is bf16-only)
        processor = AutoProcessor.from_pretrained(args.model)
        model = IntentLocForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=getattr(torch, args.dtype), device_map="cuda:0",
            attn_implementation=args.attn).eval()
        to_np = lambda x: x.float().cpu().numpy()
        sync = torch.cuda.synchronize
        grad_ctx = torch.inference_mode
    else:
        import jittor as jt

        from intentloc_jt.inference import load_model, locate

        model, processor = load_model(args.model, dtype=args.dtype)
        to_np = lambda x: np.asarray(x, dtype=np.float32)
        sync = lambda: jt.sync_all(True)
        grad_ctx = jt.no_grad

    dump, times, hits = {}, [], []
    with grad_ctx():
        for i, ex in enumerate(examples):
            w, h = ex["img_size"]
            image = Image.open(os.path.join(args.data_path, "images", ex["img_filename"]))
            if args.resize_to_pixels and w * h != args.resize_to_pixels:
                ratio = (args.resize_to_pixels / (w * h)) ** 0.5
                image = image.resize([int(w * ratio), int(h * ratio)])
            sync()
            t = time.time()
            pred = locate(model, processor, image, ex["instruction"], topk=3, return_patch_probs=True)
            sync()
            times.append(time.time() - t)
            x1, y1, x2, y2 = ex["bbox"]
            gt = [x1 / w, y1 / h, x2 / w, y2 / h]
            px, py = pred["points"][0]
            hit = int(gt[0] <= px <= gt[2] and gt[1] <= py <= gt[3])
            hits.append(hit)
            dump[f"{i}/patch_probs"] = to_np(pred["patch_probs"])
            dump[f"{i}/crosshairs"] = np.asarray(pred["crosshairs"], dtype=np.float64)
            dump[f"{i}/points"] = np.asarray(pred["points"], dtype=np.float64)
            dump[f"{i}/grid"] = np.asarray([pred["n_height"], pred["n_width"]])
            print(f"[{args.tag or args.impl}] {i:3d} {ex['group']:10s} grid {pred['n_height']}x{pred['n_width']} "
                  f"hit {hit} {times[-1]:.2f}s", flush=True)
    dump["hits"] = np.asarray(hits)
    dump["times"] = np.asarray(times)
    dump["ids"] = np.asarray([ex["id"] for ex in examples])
    np.savez(os.path.join(args.out, f"{args.tag or args.impl}.npz"), **dump)
    print(f"[{args.tag or args.impl}] hit@1 {np.mean(hits) * 100:.2f}% over {len(hits)}; "
          f"median time {np.median(times):.2f}s (first {times[0]:.1f}s)")


if __name__ == "__main__":
    main()
