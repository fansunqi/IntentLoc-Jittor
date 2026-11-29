"""Compare several prediction dumps against one oracle run (outputs of predict_sspro.py).

    python tools/parity/compare_runs.py --dir /tmp/parity/sspro8 --oracle torch_fp32 --runs jittor_fp32 torch_bf16 jittor
"""

import argparse
import os

import numpy as np


def load(d, tag):
    return dict(np.load(os.path.join(d, f"{tag}.npz")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--oracle", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args()
    o = load(a.dir, a.oracle)
    n = len(o["ids"])
    print(f"oracle: {a.oracle}  ({n} samples)\n")
    print(f"{'run':14s} {'TV to oracle (median/max)':28s} {'top1 agree':11s} {'crosshair max':14s} hit@1")
    for tag in a.runs:
        r = load(a.dir, tag)
        assert np.array_equal(r["ids"], o["ids"]), f"{tag}: different samples"
        tv, xh, agree = [], [], 0
        for i in range(n):
            pa, pb = o[f"{i}/patch_probs"].ravel(), r[f"{i}/patch_probs"].ravel()
            tv.append(0.5 * np.abs(pa - pb).sum())
            xh.append(np.abs(o[f"{i}/crosshairs"] - r[f"{i}/crosshairs"]).max())
            agree += np.abs(o[f"{i}/points"][0] - r[f"{i}/points"][0]).max() < 1e-3
        print(f"{tag:14s} {np.median(tv):.5f} / {np.max(tv):.5f}{'':12s} {agree:2d}/{n:<8d} "
              f"{np.max(xh):.5f}{'':8s} {r['hits'].mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
