"""Per-image sky for one iteration, including detectors that are (almost) entirely masked.

* "measured":  enough unmasked pixels -> the background model is fitted on them.
* "matched":   too little sky -> a constant, from the difference with overlapping images. In an overlap both
               images see the same sources, so  img_i - (img_j - bg_j)  is the sky of image i even where
               everything is masked. Chains of masked images are solved jointly (weighted least squares).
* "estimated": no overlap path to any measured image -> level of the nearest measured detectors of the same
               exposure (images linked among themselves keep their measured relative offsets).
"""
from __future__ import annotations
import numpy as np
import torch
from . import bgmodel
from .progress import bar, write


def clipped_median(v, nsig=3.0, iters=5):
    v = v[np.isfinite(v)]
    for _ in range(iters):
        if v.size == 0:
            break
        med = np.median(v)
        sig = 1.4826 * np.median(np.abs(v - med))
        keep = np.abs(v - med) <= nsig * max(sig, 1e-30)
        if keep.all():
            break
        v = v[keep]
    return (float(np.median(v)), int(v.size)) if v.size else (float("nan"), 0)


def _model(bg, info, ys, xs):
    """Background model of one cutout at rows ys, columns xs."""
    spec, coef = bg
    B = bgmodel.basis(spec, torch.from_numpy(ys.astype(np.float32)), torch.from_numpy(xs.astype(np.float32)),
                      info["h"], info["w"])
    return torch.tensordot(torch.from_numpy(np.asarray(coef, np.float32)), B, dims=1).numpy()


def overlap_difference(store, ui, uj, bg_j=None, nsamp=500_000):
    """Clipped median of img_i - img_j (minus bg_j from img_j if given) over the common area.
    Returns (difference, number of native pixels it represents)."""
    a, b = store.info(ui), store.info(uj)
    y0, y1 = max(a["y0"], b["y0"]), min(a["y0"] + a["h"], b["y0"] + b["h"])
    x0, x1 = max(a["x0"], b["x0"]), min(a["x0"] + a["w"], b["x0"] + b["w"])
    if y1 <= y0 or x1 <= x0:
        return float("nan"), 0
    s = max(1, int(np.sqrt((y1 - y0) * (x1 - x0) / nsamp)))
    ys, xs = np.arange(y0, y1, s), np.arange(x0, x1, s)
    vi = np.array(store.img(ui)[np.ix_(ys - a["y0"], xs - a["x0"])])
    vj = np.array(store.img(uj)[np.ix_(ys - b["y0"], xs - b["x0"])])
    if bg_j is not None:
        vj = vj - _model(bg_j, b, ys - b["y0"], xs - b["x0"])
    d, n = clipped_median((vi - vj).ravel())
    return d, n * s * s


def _exposure(uri):
    return "_".join(uri.split("/")[-1].split("_")[:2])  # <visit>_<exposure>


def _centre(info):
    return np.array([info["y0"] + info["h"] / 2, info["x0"] + info["w"] / 2])


def solve(store, uris, mask_of, spec, device, min_sky_frac=0.2, min_overlap_pix=20_000, desc="sky"):
    """mask_of(uri) -> bool source mask on that cutout. Returns (bg {uri: (spec, coef)}, info {uri: dict})."""
    bg, info, level = {}, {}, {}
    for u in bar(uris, desc=desc):
        img = np.asarray(store.img(u))
        valid = np.isfinite(img)
        sky = valid & ~mask_of(u)
        frac = float(sky.sum() / max(valid.sum(), 1))
        measured = frac >= min_sky_frac and sky.sum() >= 1000
        info[u] = dict(status="measured" if measured else "matched", sky_frac=frac)
        if measured:
            bg[u] = (spec, bgmodel.fit(img, sky, spec, device))
            level[u], _ = clipped_median(img[::4, ::4][sky[::4, ::4]])
    todo = [u for u in uris if u not in bg]
    if not todo:
        return bg, info
    if not bg:
        raise RuntimeError(f"no image has >= {min_sky_frac:.0%} unmasked sky; lower skymatch.min_sky_frac")

    index = {u: k for k, u in enumerate(todo)}
    rows, rhs, wts, linked, anchored = [], [], [], {u: set() for u in todo}, set()
    for i, u in enumerate(todo):
        for v in uris:
            if v == u or (v in index and index[v] < i):  # masked-masked pairs only once
                continue
            d, n = overlap_difference(store, u, v, bg.get(v))
            if n < min_overlap_pix:
                continue
            row = np.zeros(len(todo))
            row[i] = 1
            if v in index:
                row[index[v]] = -1
                linked[u].add(v)
                linked[v].add(u)
            else:
                anchored.add(u)
            rows.append(row); rhs.append(d); wts.append(n)

    # which masked images reach a measured one through overlaps
    stack = list(anchored)
    while stack:
        for v in linked[stack.pop()]:
            if v not in anchored:
                anchored.add(v)
                stack.append(v)

    # weak prior from neighbouring detectors: negligible wherever an overlap path exists,
    # and the only absolute reference for groups without one
    wmax = max(wts, default=1.0)
    for i, u in enumerate(todo):
        near = [v for v in level if _exposure(v) == _exposure(u)] or list(level)
        near = sorted(near, key=lambda v: np.linalg.norm(_centre(store.info(v)) - _centre(store.info(u))))[:4]
        row = np.zeros(len(todo))
        row[i] = 1
        rows.append(row); rhs.append(float(np.median([level[v] for v in near]))); wts.append(wmax * 1e-6)
        if u not in anchored:
            info[u]["status"] = "estimated"

    sw = np.sqrt(np.asarray(wts) / wmax)
    c = np.linalg.lstsq(np.asarray(rows) * sw[:, None], np.asarray(rhs) * sw, rcond=None)[0]
    for i, u in enumerate(todo):
        bg[u] = ("constant", np.array([c[i]]))
        info[u]["level"] = float(c[i])
    est = [u for u in todo if info[u]["status"] == "estimated"]
    if est:
        write(f"  warning: {len(est)} masked image(s) have no overlap path to measured sky; "
              f"using neighbouring detectors of the same exposure")
    return bg, info
