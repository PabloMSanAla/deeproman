"""NoiseChisel (torch) source masks: per cutout, and on a downsampled copy of the large mosaic."""
from __future__ import annotations
import warnings
import numpy as np
import torch
import torch.nn.functional as F
import noisechisel_torch as nct
from .progress import write

# third-party: harmless MPS performance note emitted on every NoiseChisel call
warnings.filterwarnings("ignore", message=".*boundary tensor is non-contiguous.*")


def _dilate(mask, iters):
    """Binary dilation with a 3x3 structuring element, applied `iters` times (= (2*iters+1)^2 square)."""
    m = mask[None, None].float()
    for _ in range(max(0, iters)):
        m = F.max_pool2d(m, 3, stride=1, padding=1)
    return m[0, 0] > 0


def detect(img, device, dilate=5, **params):
    """img: float32 array with NaN blanks -> bool numpy mask of detections, dilated by a
    3x3 kernel `dilate` times (default 5). Falls back to a robust threshold mask when the image has
    too few usable tiles for NoiseChisel's statistics."""
    t = torch.from_numpy(np.array(img, dtype=np.float32)).to(device)
    try:
        res = nct.NoiseChisel(device=device, **params)(t)
    except ValueError as e:
        write(f"  note: NoiseChisel failed on a {img.shape[1]}x{img.shape[0]} image ({str(e)[:40]}...), "
              "using a threshold mask")
        m = _robust_mask(img, dilate)
        return m, dict(det_frac=float(m.mean()), med_std=float("nan"), det_sn=float("nan"))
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


def downsample(img, weight, f, min_valid=0.5, rows=64):
    """Weighted f x f block mean of a NaN-blanked image. Blocks with fewer than min_valid finite
    pixels are NaN. The last (partial) row / column of blocks is padded with blanks."""
    ny, nx = img.shape
    sy, sx = -(-ny // f), -(-nx // f)
    out = np.full((sy, sx), np.nan, np.float32)
    for r0 in range(0, sy, rows):
        r1 = min(sy, r0 + rows)
        d = np.full(((r1 - r0) * f, sx * f), np.nan, np.float32)
        w = np.zeros_like(d)
        part = img[r0 * f:r1 * f]
        d[: part.shape[0], :nx] = part
        w[: part.shape[0], :nx] = weight[r0 * f:r1 * f]
        ok = np.isfinite(d) & (w > 0)
        d[~ok] = 0
        w[~ok] = 0
        blk = lambda a: a.reshape(r1 - r0, f, sx, f).sum(axis=(1, 3), dtype=np.float64)
        n, sw = blk(ok), blk(w)
        good = (n >= min_valid * f * f) & (sw > 0)
        out[r0:r1][good] = (blk(d * w)[good] / sw[good]).astype(np.float32)
    return out


def upsample_mask(small, f, shape, device, dilate=0, strip=2048):
    """Nearest-neighbour upscale of a binned mask to `shape`, then 3x3 dilation x `dilate` at native
    resolution (strip by strip, with a margin so strips join seamlessly)."""
    ny, nx = shape
    xi = np.arange(nx) // f
    out = np.zeros(shape, bool)
    for r0 in range(0, ny, strip):
        r1 = min(ny, r0 + strip)
        a0, a1 = max(0, r0 - dilate), min(ny, r1 + dilate)
        m = small[np.arange(a0, a1) // f][:, xi]
        if dilate > 0:
            m = _dilate(torch.from_numpy(m).to(device), dilate).cpu().numpy()
        out[r0:r1] = m[r0 - a0:r1 - a0]
    return out


def detect_binned(img, weight, device, max_size=4096, dilate=5, **params):
    """Downsample the mosaic so its longest side is <= max_size, run NoiseChisel once on the whole
    of it, and return the mask upscaled to native resolution."""
    f = max(1, -(-max(img.shape) // max_size))
    small = downsample(img, weight, f)
    m, st = detect(small, device, dilate=0, **params)
    out = upsample_mask(m, f, img.shape, device, dilate)
    fin = np.isfinite(small)
    return out, dict(bin=f, shape_binned=small.shape, det_frac=float(m[fin].mean()) if fin.any() else 0.0,
                     med_std=st["med_std"])
