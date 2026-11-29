"""PyTorch reference for the full IntentLoc model on a tiny random Qwen2.5-VL.

Run with the *original* repo on PYTHONPATH (it is only imported, never modified):

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../IntentLoc/src python tools/parity/torch_ref_model.py \
        --tokenizer <IntentLoc-GUI-7B dir> --images <dir with png/jpg> --out /tmp/parity/model_ref

Saves the tiny model in HF format (``<out>/tiny_model``), the data samples, the
collated batch, and for fp32 / bf16 / fp64: losses, eval patch distributions and
all parameter gradients of a stage-2 style loss (LM + patch + crosshair).
"""

import argparse
import copy
import glob
import json
import os
import types

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLConfig

from intentloc.dataset import DataCollator, GroundingDataset
from intentloc.inference import locate
from intentloc.modeling_intentloc import IntentLocForConditionalGeneration


def tiny_config(tokenizer_dir):
    base = json.load(open(os.path.join(tokenizer_dir, "config.json")))
    cfg = dict(base)
    cfg.update(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
               num_key_value_heads=2, max_window_layers=2, tie_word_embeddings=False,
               rope_scaling={"type": "default", "mrope_section": [4, 6, 6]},
               intentloc_num_layers=3, intentloc_num_heads=4, intentloc_dropout=0.0,
               architectures=["IntentLocForConditionalGeneration"], torch_dtype="float32")
    vc = dict(base["vision_config"])
    vc.update(depth=4, fullatt_block_indexes=[1, 3], hidden_size=64, num_heads=4, intermediate_size=96,
              out_hidden_size=128)
    cfg["vision_config"] = vc
    return Qwen2_5_VLConfig(**cfg)


def to_np(t):
    return t.detach().to(torch.float32).cpu().numpy() if t.is_floating_point() else t.detach().cpu().numpy()


def to_device(batch, device, dtype):
    out = {}
    for k, v in batch.items():
        if k == "patch_labels":
            out[k] = [x.to(device) for x in v]
        elif k == "pixel_values":
            out[k] = v.to(device, dtype)
        else:
            out[k] = v.to(device)
    return out


def run(model, batch, device, dtype):
    model.train()
    model.zero_grad(set_to_none=True)
    b = to_device(batch, device, dtype)
    out = model(**b)
    out.loss.backward()
    res = {
        "loss": out.loss.item(), "lm_loss": out.lm_loss.item(), "patch_loss": out.patch_loss.item(),
        "crosshair_loss": out.crosshair_loss.item(),
    }
    grads = {n: to_np(p.grad) for n, p in model.named_parameters() if p.grad is not None}
    model.eval()
    with torch.no_grad():
        ev = model(**b)
    probs = [to_np(p) for p in ev.patch_probs]
    return res, grads, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True, help="IntentLoc checkpoint dir (tokenizer/processor/config)")
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.makedirs(args.out, exist_ok=True)

    # ---- data: three samples with different resolutions (partial attention windows) ----
    imgs = sorted(glob.glob(os.path.join(args.images, "*.png")))[:3]
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    sizes = [(700, 460), (560, 900), (1000, 330)]
    for i, (path, size) in enumerate(zip(imgs, sizes)):
        Image.open(path).convert("RGB").resize(size).save(os.path.join(img_dir, f"{i}.png"))
    samples = [
        {"image": "0.png", "conversations": [
            {"from": "human", "value": "<image>click the search button"},
            {"from": "gpt", "value": "pyautogui.click(x=0.6312, y=0.3396)", "recipient": "os", "end_turn": True,
             "bbox_gt": [0.5765, 0.3263, 0.6859, 0.3527]}]},
        {"image": "1.png", "conversations": [
            {"from": "human", "value": "<image>drag the slider to the right end"},
            {"from": "gpt", "value": "pyautogui.dragTo(from_coord=[0.2, 0.75], to_coord=[0.9, 0.75])",
             "recipient": "os", "end_turn": True}]},
        {"image": "2.png", "conversations": [
            {"from": "system", "value": "You are a helpful GUI agent."},
            {"from": "human", "value": "<image>open settings"},
            {"from": "gpt", "value": "pyautogui.click(x=0.05, y=0.9)", "recipient": "os", "end_turn": True,
             "bbox_gt": [0.0, 0.8, 0.12, 1.0]}]},
    ]
    json.dump(samples, open(os.path.join(args.out, "data.json"), "w"))
    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"datasets:\n  - json_path: {args.out}/data.json\n    images_folder: {img_dir}/\n"
                f"    sampling_strategy: all\n")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, model_max_length=4096, padding_side="right")
    processor = AutoProcessor.from_pretrained(args.tokenizer, min_pixels=3136, max_pixels=200704)
    processor.tokenizer = tokenizer
    data_args = types.SimpleNamespace(min_pixels=3136, max_pixels=200704, max_conv_turns=10)
    ds = GroundingDataset(yaml_path, tokenizer, processor, data_args)
    items = [ds[i] for i in range(len(ds))]
    batch = DataCollator(tokenizer)(items)
    dump = {f"batch/{k}": to_np(v) for k, v in batch.items() if k != "patch_labels"}
    for i, pl in enumerate(batch["patch_labels"]):
        dump[f"batch/patch_labels/{i}"] = to_np(pl)

    # ---- model ----
    torch.manual_seed(0)
    config = tiny_config(args.tokenizer)
    model = IntentLocForConditionalGeneration(config).to(torch.float32)
    with torch.no_grad():  # non-trivial values for zero-initialized head parameters
        for n, p in model.intentloc_head.named_parameters():
            if "crosshair.fc2" in n or "gate_logit" in n or "head_mixing" in n or "spatial_scale" in n:
                p.copy_(torch.randn_like(p) * 0.5)
    model.set_loss_weights(lm=1.0, patch=0.5, crosshair=0.1)
    model_dir = os.path.join(args.out, "tiny_model")
    model.save_pretrained(model_dir, safe_serialization=True)
    processor.save_pretrained(model_dir)

    # tag, compute dtype, weights/inputs first rounded to, attention implementation
    runs = (("fp32", torch.float32, None, "sdpa"), ("fp64", torch.float64, None, "eager"),
            ("bf16", torch.bfloat16, None, "sdpa"), ("bf16_oracle", torch.float64, torch.bfloat16, "eager"))
    for tag, dtype, round_to, attn in runs:
        m = IntentLocForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32,
                                                              attn_implementation=attn)
        m = m.to(args.device)
        if round_to is not None:
            m = m.to(round_to)
        m = m.to(dtype)
        m.set_loss_weights(lm=1.0, patch=0.5, crosshair=0.1)
        b_ = dict(batch)
        if round_to is not None:
            b_["pixel_values"] = batch["pixel_values"].to(round_to)
        res, grads, probs = run(m, b_, args.device, dtype)
        for k, v in res.items():
            dump[f"{tag}/{k}"] = np.asarray(v)
        for n, g in grads.items():
            dump[f"{tag}/grad/{n}"] = g
        for i, p in enumerate(probs):
            dump[f"{tag}/patch_probs/{i}"] = p
        print(tag, res)
        if tag == "fp32":
            m.eval()
            with torch.no_grad():
                pred = locate(m, processor, os.path.join(img_dir, "0.png"), "click the search button",
                              return_patch_probs=True)
            dump["fp32/locate/patch_probs"] = pred["patch_probs"].numpy()
            dump["fp32/locate/points"] = np.asarray(pred["points"])
            dump["fp32/locate/crosshairs"] = np.asarray(pred["crosshairs"])
        del m
        torch.cuda.empty_cache()
    np.savez(os.path.join(args.out, "ref.npz"), **dump)
    print("saved", len(dump), "arrays to", args.out)


if __name__ == "__main__":
    main()
