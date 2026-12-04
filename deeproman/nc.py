"""NoiseChisel (torch) source masks: per cutout, and blockwise on the large mosaic."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
import noisechisel_torch as nct


def _dilate(mask, r):
    if r <= 0:
        return mask
    m = F.max_pool2d(mask[None, None].float(), 2 * r + 1, stride=1, padding=r)[0, 0] > 0
    return m


def detect(img, device, dilate=3, **params):
    """img: float32 array/tensor with NaN blanks -> bool numpy mask of (dilated) detections."""
    t = torch.from_numpy(np.array(img, dtype=np.float32)).to(device)
    res = nct.NoiseChisel(device=device, **params)(t)
    det = _dilate(res.detections, dilate)
    stats = dict(det_frac=float(res.detections.float().mean()), med_std=float(res.med_std), det_sn=float(res.det_sn_threshold))
    out = det.cpu().numpy()
    del t, res, det
    return out, stats


def _robust_mask(sub, dilate, nsig=3.0, smooth=5):
    """Fallback for blocks with too little valid data for NoiseChisel's tile statistics:
    smoothed image above median + nsig * (MAD-sigma of the smoothed image)."""
    t = torch.from_numpy(np.array(sub, dtype=np.float32))
    ok = torch.isfinite(t)
    if ok.sum() < 100:
        return np.zeros(sub.shape, bool)
    f = torch.where(ok, t, torch.zeros_like(t))
    k = smooth
    num = F.avg_pool2d(f[None, None], k, 1, k // 2)[0, 0]
    den = F.avg_pool2d(ok.float()[None, None], k, 1, k // 2)[0, 0].clamp_min(1e-6)
    sm = num / den
    v = sm[ok]
    med = v.median()
    sig = 1.4826 * (v - med).abs().median()
    m = (sm > med + nsig * sig) & ok
    return _dilate(m, dilate).numpy()


def detect_blocks(img, device, block=8192, margin=256, dilate=3, **params):
    """Run NoiseChisel on overlapping blocks of a huge image; keep each block's core."""
    ny, nx = img.shape
    out = np.zeros((ny, nx), bool)
    stats = []
    nfallback = 0
    for y in range(0, ny, block):
        for x in range(0, nx, block):
            y0, y1 = max(0, y - margin), min(ny, y + block + margin)
            x0, x1 = max(0, x - margin), min(nx, x + block + margin)
            sub = img[y0:y1, x0:x1]
            if not np.isfinite(sub).any():
                continue
            try:
                if np.isfinite(sub).mean() < 0.05:
                    raise ValueError("too little valid data")
                m, st = detect(sub, device, dilate, **params)
            except ValueError:  # not enough valid tiles for NoiseChisel's statistics
                m = _robust_mask(sub, dilate)
                st = dict(det_frac=float(m.mean()), med_std=float("nan"))
                nfallback += 1
            ys, xs = y - y0, x - x0
            hh, ww = min(block, ny - y), min(block, nx - x)
            out[y:y + hh, x:x + ww] = m[ys:ys + hh, xs:xs + ww]
            stats.append(st)
    return out, dict(det_frac=float(out.mean()), nfallback=nfallback,
                     med_std=float(np.nanmedian([s["med_std"] for s in stats])))
