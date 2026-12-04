"""Sky footprint of all inputs -> one mosaic WCS shared by every filter."""
from __future__ import annotations
import numpy as np
from stcal.alignment.util import compute_scale, wcs_from_sregions
from concurrent.futures import ThreadPoolExecutor
from .mast import open_wcs
from .progress import bar


def _meta(uri):
    w, wcsinfo, shape = open_wcs(uri)  # *_wcs.asdf only: no pixel data, no full _cal file
    return dict(footprint=np.asarray(w.footprint()), shape=shape), (w, wcsinfo)


def scan(uris, workers=16):
    """Footprint pass over the small *_wcs.asdf products, in parallel.
    Returns ({uri: meta}, reference {"wcs", "wcsinfo"} taken from the first URI)."""
    with ThreadPoolExecutor(workers) as ex:
        res = list(bar(ex.map(_meta, uris), desc="footprint (*_wcs.asdf)", total=len(uris)))
    meta = {u: r[0] for u, r in zip(uris, res)}
    w, wcsinfo = res[0][1]
    return meta, {"wcs": w, "wcsinfo": wcsinfo}


def build_mosaic_wcs(meta, ref, pscale_arcsec=0.11, rotation=0.0):
    """North-up mosaic WCS (gwcs) covering the union of all footprints.
    Same routine romancal's resample step uses (`make_output_wcs`)."""
    sregions = [m["footprint"] for m in meta.values()]
    ref_wcsinfo = ref["wcsinfo"]
    if pscale_arcsec is None:
        pscale = compute_scale(ref["wcs"], fiducial=np.array([ref_wcsinfo["ra_ref"], ref_wcsinfo["dec_ref"]]))
    else:
        pscale = pscale_arcsec / 3600.0
    wcs = wcs_from_sregions(sregions, ref_wcs=ref["wcs"], ref_wcsinfo=ref_wcsinfo,
                            pscale_ratio=1.0, pscale=pscale, rotation=rotation)
    return wcs, pscale * 3600.0


def describe(wcs):
    ny, nx = wcs.array_shape
    ra, dec = wcs.pixel_to_world_values(nx / 2, ny / 2)
    return dict(center_ra=float(ra), center_dec=float(dec), shape=(ny, nx))
