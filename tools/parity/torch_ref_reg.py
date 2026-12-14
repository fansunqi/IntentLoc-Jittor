"""PyTorch reference for the IntentLoc-Embodied (REG) path.

Run with the *original* repo on PYTHONPATH, against the fixture of
``make_reg_fixture.py`` and the tiny model of ``torch_ref_model.py``:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../IntentLoc/src python tools/parity/torch_ref_reg.py \
        --fixture /tmp/parity/reg_fixture --model /tmp/parity/model_ref/tiny_model \
        --out /tmp/parity/reg_ref.npz

Dumps the collated REG batch (ids, labels, pixel values, polygon patch labels,
target points) and, for both target distributions, the losses and the gradient
of every parameter.
"""

import argparse
import types

import numpy as np
import torch

from intentloc.dataset import DataCollator
from intentloc.embodied_dataset import EmbodiedREGDataset
from intentloc.modeling_intentloc import IntentLocForConditionalGeneration


def to_np(t):
    return t.detach().to(torch.float32).cpu().numpy() if t.is_floating_point() else t.detach().cpu().numpy()


def to_device(batch, device, dtype):
    out = {}
    for k, v in batch.items():
        if k in ("patch_labels", "points"):
            out[k] = [x.to(device) for x in v]
        elif k == "pixel_values":
            out[k] = v.to(device, dtype)
        else:
            out[k] = v.to(device)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from transformers import AutoProcessor, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, model_max_length=4096, padding_side="right")
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=3136, max_pixels=200704)
    processor.tokenizer = tokenizer
    data_args = types.SimpleNamespace(min_pixels=3136, max_pixels=200704, max_conv_turns=10)

    ds = EmbodiedREGDataset(f"{args.fixture}/data.yaml", tokenizer, processor, data_args)
    items = [ds[i] for i in range(len(ds))]
    batch = DataCollator(tokenizer)(items)

    dump = {f"batch/{k}": to_np(v) for k, v in batch.items() if k not in ("patch_labels", "points")}
    for i, (pl, pt) in enumerate(zip(batch["patch_labels"], batch["points"])):
        dump[f"batch/patch_labels/{i}"] = to_np(pl)
        dump[f"batch/points/{i}"] = to_np(pt)
    print("REG batch:", {k: v.shape for k, v in dump.items() if k.count("/") == 1})

    for target in ("uniform", "gaussian"):
        for tag, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
            model = IntentLocForConditionalGeneration.from_pretrained(
                args.model, torch_dtype=torch.float32,
                attn_implementation="sdpa" if tag == "fp32" else "eager")
            model.intentloc_head.target_distribution = target
            model.intentloc_head.gaussian_sigma = 1.5
            model = model.to(args.device, dtype)
            model.set_loss_weights(lm=1.0, patch=0.5, crosshair=0.1)
            model.train()
            model.zero_grad(set_to_none=True)
            out = model(**to_device(batch, args.device, dtype))
            out.loss.backward()
            for key in ("loss", "lm_loss", "patch_loss", "crosshair_loss"):
                dump[f"{target}/{tag}/{key}"] = np.asarray(getattr(out, key).item())
            for name, p in model.named_parameters():
                if p.grad is not None:
                    dump[f"{target}/{tag}/grad/{name}"] = to_np(p.grad)
            print(target, tag, {k: round(float(dump[f"{target}/{tag}/{k}"]), 6)
                                for k in ("loss", "patch_loss", "crosshair_loss")})
            del model
            torch.cuda.empty_cache()

    np.savez(args.out, **dump)
    print("saved", len(dump), "arrays to", args.out)


if __name__ == "__main__":
    main()
