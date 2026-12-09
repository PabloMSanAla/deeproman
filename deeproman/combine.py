"""Sigma-clipped combination of background-subtracted cutouts, in 2-D tiles on the GPU or CPU.

Each tile stacks only the images that touch it. Tiles are as large as the free memory of the device
allows (deep areas are split further), and cutouts are read from disk by parallel threads, one tile ahead.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from . import bgmodel, device as dv
from .progress import bar, write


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
        if _ > 0 and (new == keep).all():
            break
        keep = new
    wk = w * keep
    sw = wk.sum(0)
    mean = (x * wk).sum(0) / sw.clamp_min(1e-30)
    mean = torch.where(sw > 0, mean, torch.full_like(mean, float("nan")))
    return mean, sw, keep.sum(0)


# peak bytes per (image, pixel) of a tile
STACK_BYTES = 52                 # stack, weights and the temporaries of _clipped_mean (on the device)
HOST_BYTES = 16                  # image + weight read from disk, for the current and the next tile (RAM)
MIN_SIDE = 64


def _tiles(ny, nx, side):
    return [(r, min(ny, r + side), c, min(nx, c + side)) for r in range(0, ny, side) for c in range(0, nx, side)]


def _members(boxes, tile):
    """Indices of the cutouts (rows of y0, y1, x0, x1) that intersect the tile."""
    r0, r1, c0, c1 = tile
    return np.flatnonzero((boxes[:, 0] < r1) & (boxes[:, 1] > r0) & (boxes[:, 2] < c1) & (boxes[:, 3] > c0))


def _split(tile):
    r0, r1, c0, c1 = tile
    if r1 - r0 >= c1 - c0:
        m = (r0 + r1) // 2
        return [(r0, m, c0, c1), (m, r1, c0, c1)]
    m = (c0 + c1) // 2
    return [(r0, r1, c0, m), (r0, r1, m, c1)]


def _plan(boxes, shape, dev_budget, host_budget, on_cpu, max_side=4096):
    """List of (tile, members): start from large tiles and halve any whose stack would not fit."""
    todo, plan = _tiles(*shape, max_side)[::-1], []
    while todo:
        t = todo.pop()
        part = _members(boxes, t)
        if part.size == 0:
            continue
        h, w = t[1] - t[0], t[3] - t[2]
        cost = (part.size + 4) * h * w  # + 4 layers: background evaluation and output planes
        if on_cpu:
            fits = cost * (STACK_BYTES + HOST_BYTES) <= host_budget
        else:
            fits = cost * STACK_BYTES <= dev_budget and cost * HOST_BYTES <= host_budget
        if fits or max(h, w) <= MIN_SIDE:
            plan.append((t, part))
        else:
            todo += _split(t)[::-1]
    return plan


def combine(store, uris, bg, mosaic_shape, device, nsig=3.0, budget_gb=None, mem_fraction=0.6, readers=8):
    """bg: {uri: (spec, coef)}. Returns mosaic [ny,nx], weight-sum, n-used (numpy float32 / int16).

    budget_gb: memory for one tile's stack; None = mem_fraction of what is free on `device` right now."""
    ny, nx = mosaic_shape
    out = np.full((ny, nx), np.nan, np.float32)
    wsum = np.zeros((ny, nx), np.float32)
    nuse = np.zeros((ny, nx), np.int16)
    wsum.fill(0); nuse.fill(0)  # commit the pages now, so the free-memory reading includes them
    infos = [store.info(u) for u in uris]
    boxes = np.array([[i["y0"], i["y0"] + i["h"], i["x0"], i["x0"] + i["w"]] for i in infos])

    on_cpu = device.type == "cpu"
    host_budget = mem_fraction * dv.host_free_bytes()
    dev_budget = budget_gb * 2**30 if budget_gb else mem_fraction * dv.free_bytes(device)
    if budget_gb and on_cpu:
        host_budget = dev_budget
    plan = _plan(boxes, mosaic_shape, dev_budget, host_budget, on_cpu)
    deepest = max((p.size for _, p in plan), default=0)
    write(f"  combine: {len(plan)} tiles, up to {deepest} images each; memory budget "
          f"{(host_budget if on_cpu else dev_budget) / 2**30:.1f} GB on {device.type}"
          f"{'' if on_cpu or not budget_gb else ' (set by hand)'}")

    def read(tile, k):
        """The part of cutout k inside the tile: (image, weight, window in cutout pixels)."""
        r0, r1, c0, c1 = tile
        i = infos[k]
        a0, a1 = max(r0 - i["y0"], 0), min(r1 - i["y0"], i["h"])
        b0, b1 = max(c0 - i["x0"], 0), min(c1 - i["x0"], i["w"])
        img = np.array(store.img(uris[k])[a0:a1, b0:b1])
        wht = np.array(store.wht(uris[k])[a0:a1, b0:b1])
        return img, wht, (a0, a1, b0, b1)

    def stack(tile, part, loaded):
        r0, r1, c0, c1 = tile
        S = torch.full((len(part), r1 - r0, c1 - c0), float("nan"), device=device)
        W = torch.zeros((len(part), r1 - r0, c1 - c0), device=device)
        for j, (k, (img, wht, (a0, a1, b0, b1))) in enumerate(zip(part, loaded)):
            i = infos[k]
            spec, coef = bg[uris[k]]
            d = torch.from_numpy(img).to(device)
            d = d - bgmodel.evaluate(spec, coef, a0, a1, b0, b1, i["h"], i["w"], device)
            y, x = a0 + i["y0"] - r0, b0 + i["x0"] - c0
            S[j, y:y + a1 - a0, x:x + b1 - b0] = d
            W[j, y:y + a1 - a0, x:x + b1 - b0] = torch.from_numpy(wht).to(device)
        m, sw, n = _clipped_mean(S, W, nsig)
        out[r0:r1, c0:c1] = m.cpu().numpy()
        wsum[r0:r1, c0:c1] = sw.cpu().numpy()
        nuse[r0:r1, c0:c1] = n.cpu().numpy()

    def run(tile, part, loaded):
        try:
            stack(tile, part, loaded)
            return
        except (RuntimeError, MemoryError) as e:  # budget too optimistic (e.g. shared GPU): halve the tile
            text = str(e).lower()
            oom = isinstance(e, MemoryError) or "out of memory" in text or "can't allocate" in text
            if not oom or max(tile[1] - tile[0], tile[3] - tile[2]) <= MIN_SIDE:
                raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        write("  combine: out of memory on one tile, splitting it")
        for t in _split(tile):
            sub_part = _members(boxes, t)
            if sub_part.size:
                run(t, sub_part, list(pool.map(lambda k: read(t, k), sub_part)))

    with ThreadPoolExecutor(max(1, readers)) as pool:
        def submit(item):
            return [pool.submit(read, item[0], k) for k in item[1]]
        ahead = submit(plan[0]) if plan else None
        for n, (tile, part) in enumerate(bar(plan, desc="combine (tiles)")):
            loaded = [f.result() for f in ahead]
            ahead = submit(plan[n + 1]) if n + 1 < len(plan) else None  # read the next tile while computing
            run(tile, part, loaded)
            del loaded
    return out, wsum, nuse
