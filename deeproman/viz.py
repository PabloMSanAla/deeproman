"""Diagnostic figures for each processing stage (Agg backend, all downsampled)."""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import bgmodel


def binned(a, f, reducer=np.nanmean):
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    out = np.empty((ny // f, nx // f), np.float32)
    step = max(1, 2**26 // (nx * f))  # process in row groups
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        for r in range(0, ny // f, step):
            blk = np.asarray(a[r * f:min(ny // f, r + step) * f, :nx]).astype(np.float32)
            blk = blk.reshape(-1, f, nx // f, f)
            out[r:r + blk.shape[0]] = reducer(blk, axis=(1, 3))
    return out


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def footprint(meta, uris, mosaic_shape, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    cm = plt.get_cmap("tab10")
    visits = sorted({u.split("/")[-1].split("_")[1] for u in uris})
    for u in uris:
        p = np.asarray(meta[u]["footprint"])
        v = visits.index(u.split("/")[-1].split("_")[1])
        ax.fill(p[:, 0], p[:, 1], alpha=0.25, color=cm(v % 10), lw=0.6, ec="k")
    ax.invert_xaxis(); ax.set_aspect(1 / np.cos(np.deg2rad(np.mean([np.mean(meta[u]["footprint"][:, 1]) for u in uris]))))
    ax.set_xlabel("RA [deg]"); ax.set_ylabel("Dec [deg]")
    ax.set_title(f"{len(uris)} detectors, mosaic {mosaic_shape[1]}x{mosaic_shape[0]} px"); ax.grid(alpha=.3)
    return _save(fig, path)


def projected(store, uris, path, n=4, f=16):
    uris = uris[:n]
    fig, axs = plt.subplots(1, len(uris), figsize=(4 * len(uris), 4), squeeze=False)
    for ax, u in zip(axs[0], uris):
        b = binned(store.img(u), f)
        lo, hi = np.nanpercentile(b, [2, 99])
        ax.imshow(b, origin="lower", vmin=lo, vmax=hi, cmap="gray"); ax.set_title(u.split("/")[-1][-24:-9], fontsize=8)
        ax.axis("off")
    fig.suptitle("Projected cutouts (MJy/sr), binned x%d" % f)
    return _save(fig, path)


def mosaic_fig(mosaic, mask, path, title, f=16):
    b = binned(mosaic, f)
    m = binned(mask.view(np.uint8), f) if mask is not None else None
    fig, axs = plt.subplots(1, 2 if m is not None else 1, figsize=(14 if m is not None else 8, 7), squeeze=False)
    fin = b[np.isfinite(b)]
    lo, hi = np.percentile(fin, [1, 99]) if fin.size else (0, 1)
    sig = 1.4826 * np.median(np.abs(fin - np.median(fin))) if fin.size else 1
    axs[0, 0].imshow(b, origin="lower", cmap="gray_r", vmin=-3 * sig, vmax=10 * sig)
    axs[0, 0].set_title(title + " (stretch -3σ..10σ of binned sky)")
    if m is not None:
        axs[0, 1].imshow(m, origin="lower", cmap="magma", vmin=0, vmax=1); axs[0, 1].set_title("NoiseChisel mask (fraction)")
    for a in axs[0]: a.axis("off")
    return _save(fig, path)


def background(store, bg, uris, path, n=4, f=16):
    uris = uris[:n]
    fig, axs = plt.subplots(2, len(uris), figsize=(4 * len(uris), 8), squeeze=False)
    for j, u in enumerate(uris):
        spec, coef = bg[u]; i = store.info(u)
        h, w = i["h"], i["w"]
        import torch
        ys = torch.arange(0, h, f, dtype=torch.float32); xs = torch.arange(0, w, f, dtype=torch.float32)
        mod = (torch.tensordot(torch.tensor(coef, dtype=torch.float32), bgmodel.basis(spec, ys, xs, h, w), dims=1)).numpy()
        img = binned(store.img(u), f)
        mod = np.where(np.isfinite(img[: mod.shape[0], : mod.shape[1]]), mod[: img.shape[0], : img.shape[1]], np.nan)
        v = np.nanpercentile(mod, [1, 99])
        im = axs[0, j].imshow(mod, origin="lower", cmap="viridis"); axs[0, j].set_title(f"{spec}  Δ={v[1]-v[0]:.3g}", fontsize=9)
        plt.colorbar(im, ax=axs[0, j], fraction=.046)
        res = img[: mod.shape[0], : mod.shape[1]] - mod
        axs[1, j].imshow(res, origin="lower", cmap="gray", vmin=np.nanpercentile(res, 2), vmax=np.nanpercentile(res, 90)); axs[1, j].set_title("binned image - model", fontsize=9)
        axs[0, j].axis("off"); axs[1, j].axis("off")
    return _save(fig, path)


def depth_curve(stats, path):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot([s["iter"] for s in stats], [s["sky_rms_binned"] for s in stats], "o-")
    ax.set_xlabel("iteration"); ax.set_ylabel("sky rms (binned x16) [MJy/sr]"); ax.set_yscale("log"); ax.grid(alpha=.3)
    return _save(fig, path)
