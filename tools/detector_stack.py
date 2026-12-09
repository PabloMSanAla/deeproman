"""Median of many L2 frames per detector, in detector coordinates (sources average out).
Shows structure that is fixed to the detector: edge excess, gradients, amplifier stripes.

    python tools/detector_stack.py URI_LIST [--per-sca 30] [--out figures/detector_stack.png]
"""
import argparse, os, sys, warnings
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from deeproman import mast

BIN = 8


def frame(model):
    d = np.array(model.data, dtype=np.float32) * np.float32(model.meta.photometry.conversion_megajanskys)
    d[(np.asarray(model.dq) & 1) != 0] = np.nan          # DO_NOT_USE
    d -= np.nanmedian(d)
    n = d.shape[0] // BIN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(d[:n * BIN, :n * BIN].reshape(n, BIN, n, BIN).swapaxes(1, 2).reshape(n, n, -1), axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("uri_list")
    ap.add_argument("--per-sca", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="figures/detector_stack.png")
    a = ap.parse_args()

    groups = defaultdict(list)
    for u in mast.read_uris(a.uri_list):
        groups[(mast.filter_of(u), u.split("/")[-1].split("_")[2])].append(u)
    # spread the sample over the whole list
    pick = {k: v[::max(1, len(v) // a.per_sca)][:a.per_sca] for k, v in groups.items()}
    stacks = defaultdict(list)
    uris = [u for v in pick.values() for u in v]
    for n, (u, f) in enumerate(mast.prefetch(uris, frame, workers=a.workers), 1):
        stacks[(mast.filter_of(u), u.split("/")[-1].split("_")[2])].append(f)
        print(f"\r{n}/{len(uris)}", end="", flush=True)
    print()

    keys = sorted(stacks)
    ncol = 6
    nrow = -(-len(keys) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3 * ncol, 3 * nrow), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    print("excess over the detector centre [MJy/sr], by distance from the edge (px)")
    print(f"{'filter sca':14s}{'N':>4s}{'0-32':>10s}{'32-128':>10s}{'128-512':>10s}{'noise':>10s}")
    for ax, k in zip(axs.flat, keys):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmedian(np.stack(stacks[k]), axis=0)
        y, x = np.indices(m.shape)
        dist = np.minimum.reduce([y, x, m.shape[0] - 1 - y, m.shape[1] - 1 - x]) * BIN
        centre = np.nanmedian(m[dist > 1024])
        ring = [np.nanmedian(m[(dist >= lo) & (dist < hi)]) - centre for lo, hi in ((0, 32), (32, 128), (128, 512))]
        noise = 1.4826 * np.nanmedian(np.abs(m[dist > 1024] - centre))
        print(f"{k[0] + ' ' + k[1]:14s}{len(stacks[k]):4d}" + "".join(f"{v:10.4f}" for v in ring + [noise]))
        ax.imshow(m - centre, origin="lower", cmap="RdBu_r", vmin=-5 * noise, vmax=5 * noise)
        ax.set_title(f"{k[0]} {k[1]} (N={len(stacks[k])})", fontsize=9)
    fig.suptitle("Median L2 frame per detector minus its centre (±5σ)")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=110, bbox_inches="tight")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
