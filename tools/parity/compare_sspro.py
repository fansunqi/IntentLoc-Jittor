"""Compare per-sample predictions of the two implementations (outputs of predict_sspro.py).

    python tools/parity/compare_sspro.py --dir /tmp/parity/sspro
"""

import argparse
import os

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    args = parser.parse_args()
    t = dict(np.load(os.path.join(args.dir, "torch.npz")))
    j = dict(np.load(os.path.join(args.dir, "jittor.npz")))
    assert np.array_equal(t["ids"], j["ids"]), "different example sets"
    n = len(t["ids"])
    same_top1, l1, xh, pt = 0, [], [], []
    for i in range(n):
        assert np.array_equal(t[f"{i}/grid"], j[f"{i}/grid"]), f"grid mismatch at {i}"
        pa, pb = t[f"{i}/patch_probs"].ravel(), j[f"{i}/patch_probs"].ravel()
        l1.append(0.5 * np.abs(pa - pb).sum())                      # total-variation distance
        xh.append(np.abs(t[f"{i}/crosshairs"] - j[f"{i}/crosshairs"]).max())
        d = np.abs(t[f"{i}/points"][0] - j[f"{i}/points"][0]).max()
        pt.append(d)
        same_top1 += d < 1e-3
    l1, xh, pt = map(np.asarray, (l1, xh, pt))
    print(f"samples                         : {n}")
    print(f"identical grid sizes            : all")
    print(f"top-1 point agrees (<1e-3)      : {same_top1}/{n}")
    print(f"patch dist. TV distance         : median {np.median(l1):.4f}  max {l1.max():.4f}")
    print(f"crosshair max abs diff          : median {np.median(xh):.4f}  max {xh.max():.4f}")
    print(f"hit@1 torch / jittor            : {t['hits'].mean() * 100:.1f}% / {j['hits'].mean() * 100:.1f}% "
          f"(differ on {int((t['hits'] != j['hits']).sum())} samples)")
    print(f"median time / sample torch/jittor: {np.median(t['times']):.2f}s / {np.median(j['times']):.2f}s")


if __name__ == "__main__":
    main()
