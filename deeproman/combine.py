"""Sigma-clipped combination of background-subtracted cutouts, strip by strip on the GPU."""
from __future__ import annotations
import numpy as np
import torch
from . import bgmodel
from .progress import bar


def _clipped_mean(stack, wts, nsig=3.0, iters=5):
    """stack, wts: [N,h,W] (NaN where no data). Weighted mean after iterative sigma clipping."""
    valid = torch.isfinite(stack) & (wts > 0)
    x = torch.where(valid, stack, torch.zeros_like(stack))
    w = torch.where(valid, wts, torch.zeros_like(wts))
    cnt0 = valid.sum(0)
    keep = valid.clone()
    big = torch.where(valid, stack, torch.full_like(stack, float("nan")))
    center = torch.nanmedian(big, dim=0).values if stack.shape[0] > 2 else None
    for _ in range(iters):
        wk = w * keep
        sw = wk.sum(0)
        mean = (x * wk).sum(0) / sw.clamp_min(1e-30)
        n = keep.sum(0)
        if center is None or stack.shape[0] <= 2:
            break
        c = center if _ == 0 else mean
        var = (((x - c) ** 2) * keep).sum(0) / n.clamp_min(1)
        sig = var.sqrt()
        new = valid & ((x - c).abs() <= nsig * sig.clamp_min(1e-30)) | (n <= 2)[None] & valid
        if (new == keep).all():
            break
        keep = new
    wk = w * keep
    sw = wk.sum(0)
    mean = (x * wk).sum(0) / sw.clamp_min(1e-30)
    mean = torch.where(sw > 0, mean, torch.full_like(mean, float("nan")))
    return mean, sw, keep.sum(0)


def combine(store, uris, bg, mosaic_shape, device, nsig=3.0, budget_gb=2.0):
    """bg: {uri: (spec, coef)}. Returns mosaic [ny,nx], weight-sum, n-used (numpy float32 / int16)."""
    ny, nx = mosaic_shape
    out = np.full((ny, nx), np.nan, np.float32)
    wsum = np.zeros((ny, nx), np.float32)
    nuse = np.zeros((ny, nx), np.int16)
    infos = {u: store.info(u) for u in uris}
    # strip height from memory budget (assume ~4 stack-sized float tensors)
    nmax = max(1, max(sum(1 for i in infos.values() if i["y0"] <= r < i["y0"] + i["h"]) for r in range(0, ny, 512)))
    hs = int(max(32, min(2048, budget_gb * 2**30 / (4 * 4 * nmax * nx))))
    for r0 in bar(range(0, ny, hs), desc="combine (strips)"):
        r1 = min(ny, r0 + hs)
        part = [u for u in uris if infos[u]["y0"] < r1 and infos[u]["y0"] + infos[u]["h"] > r0]
        if not part:
            continue
        S = torch.full((len(part), r1 - r0, nx), float("nan"), device=device)
        W = torch.zeros((len(part), r1 - r0, nx), device=device)
        for j, u in enumerate(part):
            i = infos[u]
            a0, a1 = max(r0, i["y0"]) - i["y0"], min(r1, i["y0"] + i["h"]) - i["y0"]
            img = torch.from_numpy(np.array(store.img(u)[a0:a1])).to(device)
            wht = torch.from_numpy(np.array(store.wht(u)[a0:a1])).to(device)
            spec, coef = bg[u]
            img = img - bgmodel.evaluate(spec, coef, a0, a1, 0, i["w"], i["h"], i["w"], device)
            S[j, a0 + i["y0"] - r0: a1 + i["y0"] - r0, i["x0"]: i["x0"] + i["w"]] = img
            W[j, a0 + i["y0"] - r0: a1 + i["y0"] - r0, i["x0"]: i["x0"] + i["w"]] = wht
        m, sw, n = _clipped_mean(S, W, nsig)
        out[r0:r1], wsum[r0:r1], nuse[r0:r1] = m.cpu().numpy(), sw.cpu().numpy(), n.cpu().numpy()
        del S, W
    return out, wsum, nuse
