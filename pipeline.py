#!/usr/bin/env python
"""LSB-optimised Roman mosaics from a list of L2 URIs.

  python pipeline.py [uris.txt] [--config my.yaml] [--pixfrac 0.5 --kernel square --iters 3 ...]

All settings and their defaults are documented in config.yaml.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deeproman.progress import bar, write
from deeproman import config, mast, footprint, project, store as st, skymatch, rosalia_bg, nc, combine, viz, fitsio, device as dv


def log(*a):
    write(time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a))


def parse():
    ap = argparse.ArgumentParser(description="LSB-optimised Roman mosaics. Settings: config.yaml < --config < these flags.")
    ap.add_argument("uri_list", nargs="?", help="URI list file (default: uri_list in config.yaml)")
    ap.add_argument("--config", help="YAML file merged over the shipped config.yaml")
    ap.add_argument("--iters", type=int, help="iterations.n")
    ap.add_argument("--bg", nargs="+", help="iterations.background: model per iteration (last one repeats)")
    ap.add_argument("--pscale", type=float, help="mosaic.pixel_scale [arcsec/px]")
    ap.add_argument("--pixfrac", type=float, help="projection.pixfrac")
    ap.add_argument("--kernel", help="projection.kernel")
    ap.add_argument("--good-bits", help="projection.good_bits, e.g. '~DO_NOT_USE+SATURATED'")
    ap.add_argument("--nsig", type=float, help="combine.nsig")
    ap.add_argument("--dilate-iters", type=int, help="masking.dilate_iters")
    ap.add_argument("--mask-size", type=int, help="masking.max_size")
    ap.add_argument("--min-sky-frac", type=float, help="skymatch.min_sky_frac")
    ap.add_argument("--device", help="runtime.device")
    ap.add_argument("--workers", type=int, help="runtime.workers")
    ap.add_argument("--combine-gb", type=float, help="runtime.combine_gb")
    ap.add_argument("--limit", type=int, help="limit")
    ap.add_argument("--out", help="paths.out")
    ap.add_argument("--fig", help="paths.fig")
    ap.add_argument("--workdir", help="paths.workdir")
    ap.add_argument("--keep-work", action="store_true", default=None, help="runtime.keep_work")
    ap.add_argument("--force", action="store_true", help="recompute even if the mosaic is cached")
    a = ap.parse_args()
    cfg = config.load(a.config, {
        "uri_list": a.uri_list, "limit": a.limit, "iterations.n": a.iters, "iterations.background": a.bg,
        "mosaic.pixel_scale": a.pscale, "projection.pixfrac": a.pixfrac, "projection.kernel": a.kernel,
        "projection.good_bits": a.good_bits, "combine.nsig": a.nsig, "masking.dilate_iters": a.dilate_iters,
        "masking.max_size": a.mask_size, "skymatch.min_sky_frac": a.min_sky_frac, "runtime.device": a.device, "runtime.workers": a.workers, "runtime.combine_gb": a.combine_gb,
        "runtime.keep_work": a.keep_work, "paths.out": a.out, "paths.fig": a.fig, "paths.workdir": a.workdir})
    return cfg, a.force


def main():
    cfg, force = parse()
    PR, IT, MK, CB, RT, PA = (cfg["projection"], cfg["iterations"], cfg["masking"],
                              cfg["combine"], cfg["runtime"], cfg["paths"])
    nc_kw = dict(dilate=MK["dilate_iters"], **config.nc_params(cfg))
    SM, RS = cfg["skymatch"], cfg["rosalia"]
    if "rosalia" in IT["background"]:
        rosalia_bg.check(RS["components"], RS["cache"])  # fail before streaming, not after

    uri_list = cfg["uri_list"]
    uris = mast.read_uris(uri_list)[: cfg["limit"]]
    sha = mast.uri_list_hash(uri_list)
    cfgh = config.science_hash(cfg, len(uris))
    outdir, figdir = os.path.join(PA["out"], sha[:16]), os.path.join(PA["fig"], sha[:16], cfgh)
    os.makedirs(outdir, exist_ok=True)
    config.dump(cfg, os.path.join(outdir, f"config_{cfgh}.yaml"))
    device = dv.get_device(RT["device"])
    log(f"device {device} | uris {len(uris)} | uri-list sha {sha[:16]} | config {cfgh}")
    log(f"projection: pixfrac={PR['pixfrac']} kernel={PR['kernel']} good_bits={PR['good_bits']} | "
        f"pixel scale {cfg['mosaic']['pixel_scale']}\" | iterations {IT['n']}: {IT['background']} | "
        f"dilate 3x3 x{MK['dilate_iters']}")

    filters = sorted({mast.filter_of(u) for u in uris})
    todo = [f for f in filters if force or not os.path.exists(os.path.join(outdir, f"mosaic_{f}_{cfgh}.fits"))]
    if not todo:
        log("all mosaics cached in", outdir); return

    # 1. footprint of ALL images (all filters) -> one WCS, so filters align pixel to pixel
    t = time.time()
    meta, ref = footprint.scan(uris, workers=16)
    wcs, ps = footprint.build_mosaic_wcs(meta, ref, cfg["mosaic"]["pixel_scale"])
    d = footprint.describe(wcs); shape = d["shape"]
    log(f"footprint {time.time()-t:.1f}s: centre ({d['center_ra']:.4f},{d['center_dec']:.4f}) shape {shape} pscale {ps:.3f}\"")
    viz.footprint(meta, uris, shape, f"{figdir}/footprint.png")

    for filt in todo:
        fu = [u for u in uris if mast.filter_of(u) == filt]
        log(f"=== filter {filt}: {len(fu)} images")
        store = st.CutoutStore(os.path.join(PA["workdir"], f"{sha[:16]}_{filt}_{config.projection_hash(cfg, len(uris), shape)}"))
        # 2. stream + project (parallel), keeping only cutouts
        missing = [u for u in fu if not store.has(u)]
        t = time.time()
        if missing:
            pb = bar(project.project_stream(missing, wcs, ps, workers=RT["workers"], pixfrac=PR["pixfrac"],
                                    kernel=PR["kernel"], good_bits=PR["good_bits"]),
                     desc=f"stream+project {filt}", total=len(missing))
            for u, r in pb:
                store.add(u, r); del r
            log(f"projected {len(missing)} images ({time.time()-t:.0f}s)")
        else:
            log("projected cutouts found in work dir, skipping streaming")
        viz.projected(store, fu, f"{figdir}/{filt}_projected.png")

        # 3. iterative mask / background / combine
        stats, mosaic, mask = [], None, None
        for it in range(IT["n"]):
            spec = IT["background"][it]
            t = time.time()
            if spec == "rosalia":
                if it and IT["background"][it - 1] == "rosalia":
                    log(f"iter {it}: same rosalia model as the previous iteration, nothing to update")
                    break
                log(f"iter {it}: bg=rosalia ({' + '.join(RS['components'])}), nothing fitted to the data")
                bg, sky_info = rosalia_bg.backgrounds(fu, store, wcs, filt, RS, os.path.join(PA["out"], "rosalia"),
                                                      workers=RT["workers"])
                parts = "  ".join(f"{c} {np.median([v[c] for v in sky_info.values()]):.4f}" for c in RS["components"])
                log(f"  sky model, median over images [MJy/sr]: {parts} ({time.time()-t:.0f}s)")
            else:
                # it == 0: per-image NoiseChisel; it > 0: mask of the previous mosaic (computed once, below)
                log(f"iter {it}: bg={spec}, masks from {'each image' if it == 0 else 'previous mosaic'}")
                def mask_of(u, it=it):
                    if it == 0:
                        return nc.detect(store.img(u), device, **nc_kw)[0]
                    i = store.info(u)
                    return mask[i["y0"]:i["y0"] + i["h"], i["x0"]:i["x0"] + i["w"]]
                bg, sky_info = skymatch.solve(store, fu, mask_of, spec, device, desc=f"iter {it}: masks + {spec} bg",
                                              **SM)
                count = {k: sum(v["status"] == k for v in sky_info.values())
                         for k in ("measured", "matched", "estimated")}
                log(f"  sky: {count['measured']} measured, {count['matched']} matched from overlaps, "
                    f"{count['estimated']} estimated from neighbours ({time.time()-t:.0f}s)")
            mosaic, wsum, nuse = combine.combine(store, fu, bg, shape, device, nsig=CB["nsig"], budget_gb=RT["combine_gb"],
                                                 mem_fraction=RT["mem_fraction"], readers=min(RT["workers"], 16))
            log(f"  combined ({time.time()-t:.0f}s)")
            # NoiseChisel on this mosaic: used for diagnostics now and as the mask of the next iteration
            mask, nst = nc.detect_binned(mosaic, wsum, device, max_size=MK["max_size"], **nc_kw)
            b = viz.binned(mosaic, 16); bm = viz.binned(mask.view(np.uint8), 16)
            sky = b[np.isfinite(b) & (bm < 0.05)]
            rms = float(1.4826 * np.median(np.abs(sky - np.median(sky)))) if sky.size else float("nan")
            stats.append(dict(iter=it, bg=spec, sky_rms_binned=rms, det_frac=nst["det_frac"], mask_bin=nst["bin"],
                              sky={u.split("/")[-1]: v for u, v in sky_info.items()}))
            log(f"  mosaic mask (binned x{nst['bin']}): detected fraction {nst['det_frac']:.3f}; sky rms (binned x16) = {rms:.4g} MJy/sr ({time.time()-t:.0f}s)")
            viz.background(store, bg, fu, f"{figdir}/{filt}_bg_iter{it}.png")
            viz.mosaic_fig(mosaic, mask, f"{figdir}/{filt}_mosaic_iter{it}.png", f"{filt} iter {it} ({spec})")

        viz.depth_curve(stats, f"{figdir}/{filt}_depth.png")
        path = os.path.join(outdir, f"mosaic_{filt}_{cfgh}.fits")
        fitsio.write_mosaic(path, mosaic, wsum, nuse, wcs,
                            dict(filter=filt, niter=len(stats), bgspec=",".join(IT["background"]), pixfrac=PR["pixfrac"],
                                 kernel=PR["kernel"], goodbits=str(PR["good_bits"]), cfghash=cfgh, urisha=sha[:16]))
        json.dump(dict(config=cfg, stats=stats), open(os.path.join(outdir, f"mosaic_{filt}_{cfgh}.json"), "w"), indent=1)
        log("wrote", path)
        if not RT["keep_work"]:
            store.cleanup()


if __name__ == "__main__":
    main()
