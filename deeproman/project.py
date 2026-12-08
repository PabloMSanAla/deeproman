"""Project each L2 image onto the shared mosaic grid with romancal, in memory.

Only a cutout (the bounding box of the image on the mosaic grid) is returned,
together with its (x0, y0) offset, so full-size arrays are never kept.
"""
from __future__ import annotations
import copy
import numpy as np
import gwcs
from astropy.modeling import models
from gwcs.wcs import Step
from romancal.datamodels import ModelLibrary
from romancal.resample.resample import ResampleData


def cutout_bbox(footprint, mosaic_wcs, pad=3):
    ny, nx = mosaic_wcs.array_shape
    x, y = mosaic_wcs.invert(footprint[:, 0], footprint[:, 1], with_bounding_box=False)
    x0, x1 = max(int(np.floor(x.min())) - pad, 0), min(int(np.ceil(x.max())) + pad + 1, nx)
    y0, y1 = max(int(np.floor(y.min())) - pad, 0), min(int(np.ceil(y.max())) + pad + 1, ny)
    return x0, y0, x1, y1


def cutout_wcs(mosaic_wcs, x0, y0, x1, y1):
    steps = list(copy.deepcopy(mosaic_wcs).pipeline)
    first = steps[0]
    # cutout pixel (i, j) -> mosaic pixel (i + x0, j + y0) -> sky
    steps[0] = Step(first.frame, models.Shift(x0) & models.Shift(y0) | first.transform)
    w = gwcs.WCS(steps)
    w.bounding_box = ((-0.5, x1 - x0 - 0.5), (-0.5, y1 - y0 - 0.5))
    w.array_shape = (y1 - y0, x1 - x0)
    return w


def project(model, mosaic_wcs, pscale_arcsec=None, pixfrac=1.0, kernel="square", good_bits="~DO_NOT_USE"):
    """Resample one ImageModel. Returns dict(img [MJy/sr], wht, x0, y0) (float32)."""
    fp = np.asarray(model.meta.wcs.footprint())
    x0, y0, x1, y1 = cutout_bbox(fp, mosaic_wcs)
    out_wcs = cutout_wcs(mosaic_wcs, x0, y0, x1, y1)
    rs = ResampleData(
        ModelLibrary([model]), output_wcs={"wcs": out_wcs, "pixel_scale": pscale_arcsec}, pixfrac=pixfrac, kernel=kernel,
        fillval="NAN", weight_type="ivm", good_bits=good_bits, enable_ctx=False,
        enable_var=False, compute_err=None, compute_exptime=False, blend_meta=False,
        resample_on_skycell=False)
    res = rs.resample_group(range(1))
    c = float(model.meta.photometry.conversion_megajanskys)  # (MJy/sr) per (DN/s)
    img = np.asarray(res.data, dtype=np.float32) * np.float32(c)
    wht = np.asarray(res.weight, dtype=np.float32) / np.float32(c * c)
    img[wht <= 0] = np.nan
    return dict(img=img, wht=wht, x0=x0, y0=y0)


_ARRAYS = ("data", "dq", "err", "var_poisson", "var_rnoise", "var_flat")


def load_arrays(model):
    """Force the (lazy, remote) arrays that resampling needs into memory.
    Called inside worker threads so downloads overlap."""
    for name in _ARRAYS:
        if name in model:
            setattr(model, name, np.asarray(getattr(model, name)))
    return model


def project_stream(uris, mosaic_wcs, pscale_arcsec, workers=8, **kw):
    """Download + project in `workers` parallel threads; yields (uri, cutout) in order.
    At most ~2*workers images are in flight, bounding memory."""
    from .mast import prefetch
    def fn(model):
        return project(load_arrays(model), mosaic_wcs, pscale_arcsec, **kw)
    yield from prefetch(uris, fn, workers=workers, ahead=workers + 2)
