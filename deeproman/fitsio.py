import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.wcs.utils import fit_wcs_from_points


def fits_wcs(gwcs, shape):
    ny, nx = shape
    gx, gy = np.meshgrid(np.linspace(0, nx - 1, 9), np.linspace(0, ny - 1, 9))
    ra, dec = gwcs.pixel_to_world_values(gx.ravel(), gy.ravel())
    cx, cy = (nx - 1) / 2, (ny - 1) / 2
    r0, d0 = gwcs.pixel_to_world_values(cx, cy)
    return fit_wcs_from_points((gx.ravel(), gy.ravel()), SkyCoord(ra, dec, unit="deg"),
                               proj_point=SkyCoord(float(r0), float(d0), unit="deg"), projection="TAN")


def write_mosaic(path, mosaic, wht, nuse, gwcs, header_extra):
    hdr = fits_wcs(gwcs, mosaic.shape).to_header()
    for k, v in header_extra.items():
        hdr[k[:8].upper()] = v
    hdr["BUNIT"] = "MJy/sr"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(mosaic, hdr, name="SCI"),
                  fits.ImageHDU(wht, hdr, name="WHT"), fits.ImageHDU(nuse, hdr, name="N")]).writeto(path, overwrite=True)
