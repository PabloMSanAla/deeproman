"""Per-image background models fitted on sky pixels (mask-aware), on the GPU.

spec: "constant" | "plane" | "zernike:N" (all radial orders <= N) are fitted;
"rosalia" is a predicted sky (see rosalia_bg.py), evaluated here but never fitted.
Coordinates are normalised over each cutout so the Zernike unit disk
circumscribes the cutout.  Only coefficients are stored; the model is
evaluated on demand for any pixel window.
"""
from __future__ import annotations
from math import factorial
import numpy as np
import torch


def _zernike_terms(order):
    return [(n, m) for n in range(order + 1) for m in range(-n, n + 1, 2)]


def _radial(n, m, rho):
    m = abs(m)
    out = torch.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = (-1) ** k * factorial(n - k) / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
        out = out + c * rho ** (n - 2 * k)
    return out


def nterms(spec):
    kind, _, arg = spec.partition(":")
    if kind == "rosalia" and not arg:
        return 0  # nothing to fit
    if kind == "constant":
        return 1
    if kind == "plane":
        return 3
    if kind == "zernike":
        return len(_zernike_terms(int(arg)))
    raise ValueError(spec)


def basis(spec, ys, xs, h, w):
    """ys [Ny], xs [Nx] (torch, pixel coords in the cutout) -> basis [K, Ny, Nx]."""
    kind, _, arg = spec.partition(":")
    R = 0.5 * float(np.hypot(h, w))
    y = ((ys - (h - 1) / 2) / R)[:, None].expand(-1, xs.numel())
    x = ((xs - (w - 1) / 2) / R)[None, :].expand(ys.numel(), -1)
    one = torch.ones_like(x)
    if kind == "constant":
        return one[None]
    if kind == "plane":
        return torch.stack([one, x, y])
    rho, th = torch.sqrt(x * x + y * y), torch.atan2(y, x)
    B = []
    for n, m in _zernike_terms(int(arg)):
        r = _radial(n, m, rho)
        B.append(r if m == 0 else r * (torch.cos(m * th) if m > 0 else torch.sin(-m * th)))
    return torch.stack(B)


def fit(img, sky_mask, spec, device, nsamp=3_000_000, clip=(3.0, 4)):
    """img: float32 array [h,w] (NaN = blank); sky_mask: bool array True where pixel may be used.
    Returns coefficient vector (float64 numpy)."""
    h, w = img.shape
    s = max(1, int(np.sqrt(h * w / nsamp)))
    sub = np.asarray(img[::s, ::s])
    ok = np.isfinite(sub) & np.asarray(sky_mask[::s, ::s])
    ys = torch.arange(0, h, s, device=device, dtype=torch.float32)[: sub.shape[0]]
    xs = torch.arange(0, w, s, device=device, dtype=torch.float32)[: sub.shape[1]]
    B = basis(spec, ys, xs, h, w)
    K = B.shape[0]
    A = B.reshape(K, -1)
    y = torch.from_numpy(np.where(ok, sub, 0).astype(np.float32)).to(device).reshape(-1)
    m = torch.from_numpy(ok).to(device).reshape(-1)
    coef = torch.zeros(K, dtype=torch.float64)
    for it in range(clip[1] + 1):
        Am = A[:, m]
        ym = y[m]
        AtA = (Am @ Am.T).cpu().double()
        Aty = (Am @ ym).cpu().double()
        coef = torch.linalg.lstsq(AtA, Aty[:, None]).solution[:, 0]
        if it == clip[1]:
            break
        res = y - (coef.float().to(device)[:, None] * A).sum(0)
        sig = 1.4826 * torch.median(res[m].abs())
        newm = m & (res.abs() < clip[0] * sig)
        if newm.sum() == m.sum():
            break
        m = newm
    return coef.numpy()


def model(spec, coef, ys, xs, h, w, device):
    """Background at rows ys, columns xs (torch, cutout pixels) -> torch [len(ys), len(xs)]."""
    if spec != "rosalia":
        c = torch.from_numpy(np.asarray(coef, dtype=np.float32)).to(device)
        return torch.tensordot(c, basis(spec, ys, xs, h, w), dims=1)
    # coef: detector-frame map + cubic cutout->detector mapping; sample the map bilinearly
    u = (xs / w)[None, :].expand(ys.numel(), -1)
    v = (ys / h)[:, None].expand(-1, xs.numel())
    terms = [(i, j) for i in range(4) for j in range(4 - i)]
    G = coef["map"].shape[0]
    grid = []
    for key in ("px", "py"):
        det = sum(float(c) * u ** i * v ** j for c, (i, j) in zip(coef[key], terms))
        grid.append((2 * (det + 0.5) / coef["npix"] - 1).clamp(-1 + 1 / G, 1 - 1 / G))  # hold edge values
    m = torch.from_numpy(np.asarray(coef["map"], np.float32)).to(device)[None, None]
    return torch.nn.functional.grid_sample(m, torch.stack(grid, -1)[None], mode="bilinear",
                                           align_corners=False)[0, 0]


def evaluate(spec, coef, y0, y1, x0, x1, h, w, device):
    """Model over cutout rows [y0,y1) and columns [x0,x1) -> torch [y1-y0, x1-x0]."""
    ys = torch.arange(y0, y1, device=device, dtype=torch.float32)
    xs = torch.arange(x0, x1, device=device, dtype=torch.float32)
    return model(spec, coef, ys, xs, h, w, device)
