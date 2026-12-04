#!/usr/bin/env python
"""LSB-optimised Roman mosaics from a list of L2 URIs.

  python pipeline.py ngc1316_uris_short.txt --iters 3 --bg constant plane zernike:3
"""
import argparse, hashlib, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deeproman.progress import bar, write
from deeproman import mast, footprint, project, store as st, bgmodel, nc, combine, viz, fitsio, device as dv


def log(*a):
    write(time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("uri_list")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--bg", nargs="+", default=["constant", "plane", "zernike:3"],
                    help="background model per iteration (last one repeats)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N URIs (testing)")
    ap.add_argument("--pscale", type=float, default=0.11, help="mosaic pixel scale [arcsec]")
    ap.add_argument("--nsig", type=float, default=3.0, help="sigma clip for combination")
    ap.add_argument("--dilate-iters", type=int, default=5,
                    help="NoiseChisel mask dilation: 3x3 kernel applied this many times")
    ap.add_argument("--block", type=int, default=8192, help="NoiseChisel block size on the mosaic")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--fig", default="figures")
    ap.add_argument("--workdir", default="work")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    uris = mast.read_uris(a.uri_list)[: a.limit]
    sha = mast.uri_list_hash(a.uri_list)
    cfg = dict(iters=a.iters, bg=[a.bg[min(i, len(a.bg) - 1)] for i in range(a.iters)], pscale=a.pscale,
               nsig=a.nsig, dilate_kernel=3, dilate_iters=a.dilate_iters, n=len(uris))
    cfgh = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    outdir, figdir = os.path.join(a.out, sha[:16]), os.path.join(a.fig, sha[:16])
    os.makedirs(outdir, exist_ok=True)
    device = dv.get_device(a.device)
    log("device", device, "| uris", len(uris), "| sha", sha[:16], "| cfg", cfg)

    filters = sorted({mast.filter_of(u) for u in uris})
    todo = [f for f in filters if a.force or not os.path.exists(os.path.join(outdir, f"mosaic_{f}_{cfgh}.fits"))]
    if not todo:
        log("all mosaics cached in", outdir); return

    # 1. footprint of ALL images (all filters) -> one WCS, so filters align pixel to pixel
    t = time.time()
    meta, ref = footprint.scan(uris, workers=16)
    wcs, ps = footprint.build_mosaic_wcs(meta, ref, a.pscale)
    d = footprint.describe(wcs); shape = d["shape"]
    log(f"footprint {time.time()-t:.1f}s: centre ({d['center_ra']:.4f},{d['center_dec']:.4f}) shape {shape} pscale {ps:.3f}\"")
    viz.footprint(meta, uris, shape, f"{figdir}/footprint.png")

    for filt in todo:
        fu = [u for u in uris if mast.filter_of(u) == filt]
        log(f"=== filter {filt}: {len(fu)} images")
        store = st.CutoutStore(os.path.join(a.workdir, f"{sha[:16]}_{filt}"))
        # 2. stream + project (parallel), keeping only cutouts
        missing = [u for u in fu if not store.has(u)]
        t = time.time()
        if missing:
            pb = bar(project.project_stream(missing, wcs, ps, workers=a.workers),
                     desc=f"stream+project {filt}", total=len(missing))
            for u, r in pb:
                store.add(u, r); del r
            log(f"projected {len(missing)} images ({time.time()-t:.0f}s)")
        else:
            log("projected cutouts found in work dir, skipping streaming")
        viz.projected(store, fu, f"{figdir}/{filt}_projected.png")

        # 3. iterative mask / background / combine
        stats, mosaic, mask = [], None, None
        for it in range(cfg["iters"]):
            spec = cfg["bg"][it]
            t = time.time()
            # it == 0: per-image NoiseChisel; it > 0: mask of the previous mosaic (computed once, below)
            log(f"iter {it}: bg={spec}, masks from {'each image' if it == 0 else 'previous mosaic'}")
            bg = {}
            for u in bar(fu, desc=f"iter {it}: masks + {spec} bg"):
                i = store.info(u); img = store.img(u)
                if it == 0:
                    m, _ = nc.detect(img, device, dilate=a.dilate_iters)
                else:
                    m = mask[i["y0"]:i["y0"] + i["h"], i["x0"]:i["x0"] + i["w"]]
                bg[u] = (spec, bgmodel.fit(img, ~m, spec, device))
            log(f"  backgrounds fitted ({time.time()-t:.0f}s)")
            mosaic, wsum, nuse = combine.combine(store, fu, bg, shape, device, nsig=a.nsig)
            log(f"  combined ({time.time()-t:.0f}s)")
            # NoiseChisel on this mosaic: used for diagnostics now and as the mask of the next iteration
            mask, nst = nc.detect_blocks(mosaic, device, block=a.block, dilate=a.dilate_iters)
            b = viz.binned(mosaic, 16); bm = viz.binned(mask.view(np.uint8), 16)
            sky = b[np.isfinite(b) & (bm < 0.05)]
            rms = float(1.4826 * np.median(np.abs(sky - np.median(sky)))) if sky.size else float("nan")
            stats.append(dict(iter=it, bg=spec, sky_rms_binned=rms, det_frac=nst["det_frac"]))
            log(f"  mosaic mask: detected fraction {nst['det_frac']:.3f}; sky rms (binned x16) = {rms:.4g} MJy/sr ({time.time()-t:.0f}s)")
            viz.background(store, bg, fu, f"{figdir}/{filt}_bg_iter{it}.png")
            viz.mosaic_fig(mosaic, mask, f"{figdir}/{filt}_mosaic_iter{it}.png", f"{filt} iter {it} ({spec})")

        viz.depth_curve(stats, f"{figdir}/{filt}_depth.png")
        path = os.path.join(outdir, f"mosaic_{filt}_{cfgh}.fits")
        fitsio.write_mosaic(path, mosaic, wsum, nuse, wcs,
                            dict(filter=filt, niter=cfg["iters"], bgspec=",".join(cfg["bg"]), urisha=sha[:16]))
        json.dump(dict(cfg=cfg, stats=stats), open(os.path.join(outdir, f"mosaic_{filt}_{cfgh}.json"), "w"), indent=1)
        log("wrote", path)
        if not a.keep_work:
            store.cleanup()


if __name__ == "__main__":
    main()
