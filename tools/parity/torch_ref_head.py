"""PyTorch reference dump for the IntentLoc head (run with the *original* repo on PYTHONPATH).

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../IntentLoc/src python tools/parity/torch_ref_head.py --out /tmp/head_ref

Writes one ``.npz`` per (dtype, case): head weights, inputs, outputs, losses and
gradients of every parameter and of the differentiable inputs.
"""

import argparse
import os

import numpy as np
import torch

from intentloc.modeling_intentloc import IntentLocHead, patch_centers_for_grid


def to_np(t):
    return t.detach().float().cpu().numpy()


def make_case(d_model, num_layers, num_heads, dtype, use_dual, use_crosshair, seed, device):
    torch.manual_seed(seed)
    head = IntentLocHead(d_model=d_model, num_layers=num_layers, num_heads=num_heads, dropout=0.0,
                         use_dual_visual_fusion=use_dual, use_crosshair=use_crosshair)
    # Non-trivial values for the zero-initialized parameters, so they matter in the test.
    with torch.no_grad():
        for name, p in head.named_parameters():
            if "crosshair.fc2" in name or "gate_logit" in name or "head_mixing" in name or "spatial_scale" in name:
                p.copy_(torch.randn_like(p) * 0.5)
    head = head.to(device=device, dtype=dtype)

    # batch of 3: different grids, different query counts, one sample masked out of the loss
    grids = [(4, 5), (3, 6), (2, 3)]
    n_q = [1, 2, 1]
    batch = len(grids)
    max_v = max(h * w for h, w in grids)
    max_q = max(n_q)
    g = torch.Generator().manual_seed(seed + 1)
    raw = torch.zeros(batch, max_v, d_model)
    ctx = torch.zeros(batch, max_v, d_model)
    query = torch.zeros(batch, max_q, d_model)
    centers = torch.zeros(batch, max_v, 2)
    labels = torch.zeros(batch, max_q, max_v)
    vis_pad = torch.ones(batch, max_v, dtype=torch.bool)
    q_pad = torch.ones(batch, max_q, dtype=torch.bool)
    for i, (h, w) in enumerate(grids):
        n = h * w
        raw[i, :n] = torch.randn(n, d_model, generator=g)
        ctx[i, :n] = torch.randn(n, d_model, generator=g)
        query[i, : n_q[i]] = torch.randn(n_q[i], d_model, generator=g)
        centers[i, :n] = patch_centers_for_grid(h, w, "cpu", dtype).float()
        for j in range(n_q[i]):
            idx = torch.randperm(n, generator=g)[: 1 + j * 2]
            labels[i, j, idx] = 1.0
        vis_pad[i, :n] = False
        q_pad[i, : n_q[i]] = False
    sample_mask = torch.tensor([1.0, 1.0, 0.0])

    def run(run_dtype, head_):
        inputs = dict(
            raw_visual=raw.to(device, dtype).to(run_dtype).requires_grad_(True),
            query=query.to(device, dtype).to(run_dtype).requires_grad_(True),
            contextual_visual=ctx.to(device, dtype).to(run_dtype).requires_grad_(True) if use_dual else None,
            patch_centers=centers.to(device, dtype).to(run_dtype),
            visual_padding_mask=vis_pad.to(device),
            query_padding_mask=q_pad.to(device),
            patch_labels=labels.to(device, dtype).to(run_dtype),
            sample_mask=sample_mask.to(device, dtype).to(run_dtype),
        )
        out = head_(**inputs)
        loss = out.patch_loss + (0.2 * out.crosshair_loss if out.crosshair_loss is not None else 0.0)
        loss.backward()
        return inputs, out

    oracle = None
    if True:
        # fp64 computation on the same (dtype-rounded) weights and inputs
        import copy
        head32 = copy.deepcopy(head).double()
        o_inputs, o_out = run(torch.float64, head32)
        oracle = {f"oracle_grad/{n}": to_np(p.grad) for n, p in head32.named_parameters()}
        oracle.update({f"oracle_grad_input/{k}": to_np(v.grad) for k, v in o_inputs.items()
                       if v is not None and v.requires_grad})
        oracle["oracle/patch_probs"] = to_np(o_out.patch_probs)
        oracle["oracle/patch_logits"] = to_np(o_out.patch_logits)
        for l, c in enumerate(o_out.crosshairs):
            oracle[f"oracle/crosshair_{l}"] = to_np(c)
        oracle["oracle/patch_loss"] = np.asarray(o_out.patch_loss.item())
        if o_out.crosshair_loss is not None:
            oracle["oracle/crosshair_loss"] = np.asarray(o_out.crosshair_loss.item())
    inputs, out = run(dtype, head)

    dump = {f"param/{n}": to_np(p) for n, p in head.named_parameters()}
    dump.update({f"grad/{n}": to_np(p.grad) for n, p in head.named_parameters()})
    for k, v in inputs.items():
        if v is None:
            continue
        dump[f"input/{k}"] = v.detach().cpu().numpy() if v.dtype == torch.bool else to_np(v)
        if v.requires_grad:
            dump[f"grad_input/{k}"] = to_np(v.grad)
    dump["out/patch_probs"] = to_np(out.patch_probs)
    dump["out/patch_logits"] = to_np(out.patch_logits)
    for l, c in enumerate(out.crosshairs):
        dump[f"out/crosshair_{l}"] = to_np(c)
    dump["out/patch_loss"] = np.asarray(out.patch_loss.item())
    if out.crosshair_loss is not None:
        dump["out/crosshair_loss"] = np.asarray(out.crosshair_loss.item())
    if oracle is not None:
        dump.update(oracle)
    meta = dict(d_model=d_model, num_layers=num_layers, num_heads=num_heads, use_dual=use_dual,
                use_crosshair=use_crosshair, dtype=str(dtype).replace("torch.", ""))
    return dump, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = [
        ("tiny_fp32", 64, 3, 4, torch.float32, True, True),
        ("tiny_fp32_ablation", 64, 2, 4, torch.float32, False, False),
        ("wide_fp32", 896, 4, 8, torch.float32, True, True),
        ("wide_bf16", 896, 4, 8, torch.bfloat16, True, True),
    ]
    for i, (name, d, l, h, dt, dual, xh) in enumerate(cases):
        dump, meta = make_case(d, l, h, dt, dual, xh, seed=100 + i, device=args.device)
        np.savez(os.path.join(args.out, f"{name}.npz"), **dump, **{f"meta/{k}": np.asarray(v) for k, v in meta.items()})
        print("wrote", name, "patch_loss", float(dump["out/patch_loss"]))


if __name__ == "__main__":
    main()
