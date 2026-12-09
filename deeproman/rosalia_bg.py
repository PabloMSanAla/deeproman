"""Physical sky model from ROSALIA (https://github.com/Borlaff/ROSALIA): background spec "rosalia".

Per detector image, with nothing fitted to the data:
  zodiacal  : STScI zodiacal spectrum for the position and day, averaged over the filter
  thermal   : ROSALIA's thermal self-emission (per-pixel map if the cache has one, else one value per SCA)
  straylight: ROSALIA's out-of-field star light (8x8 map per SCA, from its NDI transfer maps)
All are converted to MJy/sr. Everything needed comes from the small *_wcs.asdf files.

Install:  editable, from a clone (see environment.yaml)
Data:     $ROSALIACACHE (see ROSALIA's installation page)
"""
from __future__ import annotations
import hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from .mast import open_wcs_meta, with_retry
from .progress import bar, write

COMPONENTS = ("zodiacal", "thermal", "straylight")
NPIX = 4088                      # science pixels per detector side
GRID = 64                        # the model is tabulated on a GRID x GRID map per detector
PIXEL_SR = np.deg2rad(0.11 / 3600) ** 2


def check(components, cache=None):
    """Fail early, with a useful message, if ROSALIA or its data are missing."""
    if cache:
        os.environ["ROSALIACACHE"] = os.path.expanduser(cache)
    try:
        import rosalia  # noqa: F401
    except ImportError as e:
        raise RuntimeError(f"background 'rosalia' needs ROSALIA and zodipy, see environment.yaml  ({e})") from None
    if set(components) & {"thermal", "straylight"}:
        root = os.environ.get("ROSALIACACHE")
        if "straylight" in components:
            need = f"{root}/CORE/NDI/RST/ndi_lvl1/lvl1_SCA_1.pkl"
            if not root or not os.path.exists(need):
                raise RuntimeError(f"straylight needs the current ROSALIA data cache (missing {need}). "
                                   "Set ROSALIACACHE / rosalia.cache, or remove 'straylight' from rosalia.components.")


def _sca(meta):
    return int(meta["instrument"]["detector"][3:])


def _mjd(meta):
    from astropy.time import Time
    return float(Time(meta["exposure"]["start_time"]).mjd)


def mjysr_per_electron_rate(filt, sca):
    """Surface brightness (MJy/sr) that produces 1 e-/s/pixel."""
    try:
        from romanisim.models.bandpass import compute_abflux
    except ImportError:
        from romanisim.bandpass import compute_abflux
    name = {"F062": "R062", "F087": "Z087", "F106": "Y106", "F129": "J129", "F146": "W146",
            "F158": "H158", "F213": "K213"}.get(filt, filt)      # romanisim's names
    abflux = compute_abflux(sca)[f"SCA{sca:02d}"][name]          # e-/s for a 0 AB mag (3631 Jy) source
    return 3631.0 / (abflux * 1e6 * PIXEL_SR)


_cache = {}


def _filter(filt):
    if ("filter", filt) not in _cache:
        from rosalia.telescopes import get_filter
        _cache["filter", filt] = get_filter(filter_name=filt, telescope="RST", instrument="WFI", detector="WFI")
    return _cache["filter", filt]


def zodiacal(ra, dec, mjd, filt, downloads):
    """Band-averaged zodiacal surface brightness [MJy/sr]."""
    import healpy as hp
    from astropy.time import Time
    from rosalia.sky import background
    pix = int(hp.ang2pix(128, ra, dec, lonlat=True))          # tiling of the STScI background cache
    if ("zodi", pix) not in _cache:
        # ROSALIA saves its downloaded reference files in the current directory: keep them in our cache
        here = os.getcwd()
        os.makedirs(downloads, exist_ok=True)
        os.chdir(downloads)
        try:
            _cache["zodi", pix] = with_retry(lambda: background(ra, dec, False), "zodiacal cache").bkg_data
        finally:
            os.chdir(here)
    d = _cache["zodi", pix]
    day = int(float(Time(mjd, format="mjd").yday.split(":")[1])) - 1
    days = np.asarray(d["calendar"])
    dist = np.minimum(np.abs(days - day), 365 - np.abs(days - day))
    if dist.size == 0 or dist.min() > 5:
        raise RuntimeError(f"no zodiacal data within 5 days of day {day} at ({ra:.3f}, {dec:.3f})")
    k = int(np.argmin(dist))
    if dist[k] and ("zodi-day", day) not in _cache:  # edge of the visibility window
        _cache["zodi-day", day] = True
        write(f"  note: zodiacal cache has no day {day} for this field, using day {days[k]}")
    f = _filter(filt)
    wave = np.asarray(f["wavelength_bins"], float) / 1e4                   # micron
    trans = np.asarray(f["transmission_bins"], float)
    spec = np.interp(wave, d["wave_array"], d["zodi_bg"][k])
    return float(np.sum(spec * trans / wave) / np.sum(trans / wave))


def thermal(filt, sca):
    """Thermal self-emission [e-/s/pixel] as a GRID x GRID map."""
    from rosalia import thermal as th
    path = os.path.join(os.environ.get("ROSALIACACHE", ""), "CORE", "THERMAL", f"{filt}_thermal.txt")
    if filt in ("F146", "F184", "F213") and os.path.exists(path):
        # get_thermal_background compares strings with "is": pass the interned object
        full = np.asarray(th.get_thermal_background(sys.intern(filt), sca), np.float64)
        edges = np.linspace(0, full.shape[0], GRID + 1).astype(int)
        rows = np.add.reduceat(full, edges[:-1], axis=0)
        return np.add.reduceat(rows, edges[:-1], axis=1) / np.outer(np.diff(edges), np.diff(edges))
    if ("flat-thermal", filt) not in _cache and filt in ("F146", "F184", "F213"):
        _cache["flat-thermal", filt] = True
        write(f"  note: no thermal map for {filt} in ROSALIACACHE, using one value per detector")
    return np.full((GRID, GRID), th.ThermalBackground.thermal[filt][sca - 1], float)


def _outside_focal_plane(ra, dec, quaternion, ra0, dec0):
    """True for sources that fall on none of the 18 detectors of this pointing."""
    import pysiaf
    from matplotlib.path import Path
    from scipy.spatial.transform import Rotation
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if "siaf" not in _cache:
        _cache["siaf"] = pysiaf.Siaf("Roman")
    att = Rotation.from_quat(quaternion).as_matrix()
    frame = SkyCoord(ra0 * u.deg, dec0 * u.deg).skyoffset_frame()

    def plane(a, d):
        c = SkyCoord(np.asarray(a) * u.deg, np.asarray(d) * u.deg).transform_to(frame)
        return np.c_[c.lon.wrap_at(180 * u.deg).deg, c.lat.deg]

    pts = plane(ra, dec)
    near = np.hypot(*pts.T) < 2.0
    inside = np.zeros(len(pts), bool)
    for k in range(1, 19):
        v2, v3 = _cache["siaf"][f"WFI{k:02d}_FULL"].corners("tel")
        cr, cd = pysiaf.utils.rotations.pointing(att, np.asarray(v2), np.asarray(v3))
        inside[near] |= Path(plane(cr, cd)).contains_points(pts[near])
    return ~inside


def straylight(meta, filt, sca, cachedir, g_mag_max=15, radius=1.0):
    """Out-of-field star light [e-/s/pixel] as a GRID x GRID map."""
    import astropy.units as u
    from astropy import constants as const
    from astropy.wcs import WCS
    from scipy.ndimage import map_coordinates
    from rosalia.attitude import quaternion_to_WFICEN
    from rosalia.psf import get_hybrid_catalog
    from rosalia.roman import roman_estimate_straylight_SCA

    q = meta["pointing"]["quaternion"]
    att = quaternion_to_WFICEN(q)
    ra0, dec0 = float(att["ra_wficen"]), float(att["dec_wficen"])
    pa = float(att["pa_wficen"]) - 60                  # ROSALIA's convention for the WFI position angle
    mjd, f = _mjd(meta), _filter(filt)

    # one catalogue per pointing and day (dithers within ~0.05 deg share it)
    tag = f"cat_{filt}_{round(ra0 * 20) / 20:.2f}_{round(dec0 * 20) / 20:.2f}_{int(mjd)}_g{g_mag_max}_r{radius}"
    if ("cat", tag) not in _cache:
        import pandas as pd
        path = os.path.join(cachedir, tag + ".csv")
        if os.path.exists(path):
            _cache["cat", tag] = pd.read_csv(path)
        else:
            write("  querying star catalogues (Gaia/2MASS/WISE/JPL) for a new pointing ...")
            _cache["cat", tag] = with_retry(lambda: get_hybrid_catalog(
                ra=ra0, dec=dec0, radius=radius, lambda_ref=f["lambda_ref"], MJD=mjd, observer="Roman",
                g_mag_max=g_mag_max, query_filename=path), "star catalogue", tries=5, base=5.0)
    cat = _cache["cat", tag]
    out = _outside_focal_plane(cat["ra"].to_numpy(float), cat["dec"].to_numpy(float), q, ra0, dec0)
    cat = cat[out & np.isfinite(cat["mag_lambda"].to_numpy(float))]
    irradiance = (const.c * (f["lambda_max"] - f["lambda_min"]) / f["lambda_ref"] ** 2
                  * (10 ** (-0.4 * (cat["mag_lambda"].to_numpy(float) + 56.1))) * u.W / u.m ** 2 / u.Hz)
    dummy = WCS(naxis=2)                               # only used by ROSALIA to report subarray positions
    dummy.wcs.ctype, dummy.wcs.crval, dummy.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [ra0, dec0], [-3e-5, 3e-5]
    db = roman_estimate_straylight_SCA(
        data_shape=[NPIX, NPIX], wcs=dummy, SCA=sca, filter_identity=f, ra_stars=cat["ra"].to_numpy(float),
        dec_stars=cat["dec"].to_numpy(float), irradiance_stars=irradiance, cat_id=cat["cat_id"].to_numpy(),
        source_id=cat["source_id"].to_numpy(), ra_point=ra0, dec_point=dec0, pa_point=pa)
    # subarray values -> smooth GRID map (bilinear between subarray centres, flat beyond them)
    xs, ys = np.unique(db["xmid"]), np.unique(db["ymid"])
    coarse = np.zeros((len(ys), len(xs)))
    coarse[np.searchsorted(ys, db["ymid"]), np.searchsorted(xs, db["xmid"])] = db["straylight_total"]
    c = (np.arange(GRID) + 0.5) * NPIX / GRID - 0.5
    iy, ix = np.interp(c, ys, np.arange(len(ys))), np.interp(c, xs, np.arange(len(xs)))
    return map_coordinates(coarse, np.meshgrid(iy, ix, indexing="ij"), order=1)


def detector_model(meta, filt, components, cachedir, **stray_kw):
    """(GRID x GRID model [MJy/sr], {component: median MJy/sr})."""
    sca = _sca(meta)
    k = mjysr_per_electron_rate(filt, sca)
    total, parts = np.zeros((GRID, GRID)), {}
    for name in components:
        if name == "zodiacal":
            m = np.full((GRID, GRID), zodiacal(meta["wcsinfo"]["ra_ref"], meta["wcsinfo"]["dec_ref"], _mjd(meta), filt,
                                              os.path.join(cachedir, "downloads")))
        elif name == "thermal":
            m = thermal(filt, sca) * k
        else:
            m = straylight(meta, filt, sca, cachedir, **stray_kw) * k
        total += m
        parts[name] = float(np.median(m))
    return total.astype(np.float32), parts


def cutout_to_detector(wcs_l2, mosaic_wcs, info):
    """Cubic mapping from normalised cutout pixels (x/w, y/h) to detector pixels, for one cutout."""
    g = np.linspace(0, NPIX - 1, 9)
    xd, yd = (a.ravel() for a in np.meshgrid(g, g))
    ra, dec = wcs_l2(xd, yd, with_bounding_box=False)
    xm, ym = mosaic_wcs.invert(ra, dec, with_bounding_box=False)
    u, v = (xm - info["x0"]) / info["w"], (ym - info["y0"]) / info["h"]
    A = np.stack([u ** i * v ** j for i in range(4) for j in range(4 - i)], axis=1)
    return tuple(np.linalg.lstsq(A, t, rcond=None)[0] for t in (xd, yd))


def backgrounds(uris, store, mosaic_wcs, filt, cfg, cachedir, workers=8):
    """({uri: ("rosalia", coef)}, {uri: info}) for bgmodel / combine. Detector models are cached on disk."""
    components = cfg["components"]
    check(components, cfg.get("cache"))
    stray_kw = dict(g_mag_max=cfg["g_mag_max"], radius=cfg["radius_deg"])
    key = hashlib.sha256(json.dumps([components, stray_kw], sort_keys=True).encode()).hexdigest()[:8]
    os.makedirs(os.path.join(cachedir, key), exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        wm = list(bar(ex.map(open_wcs_meta, uris), desc="rosalia: metadata", total=len(uris)))
    bg, info = {}, {}
    for u, (wcs_l2, meta) in bar(list(zip(uris, wm)), desc="rosalia: sky models"):
        path = os.path.join(cachedir, key, u.split("/")[-1].replace("_cal.asdf", ".npz"))
        if os.path.exists(path):
            z = np.load(path)
            model, parts = z["model"], json.loads(str(z["parts"]))
        else:
            model, parts = detector_model(meta, filt, components, cachedir, **stray_kw)
            np.savez(path, model=model, parts=json.dumps(parts))
        px, py = cutout_to_detector(wcs_l2, mosaic_wcs, store.info(u))
        bg[u] = ("rosalia", dict(map=model, px=px, py=py, npix=NPIX))
        info[u] = dict(status="rosalia", level=float(np.median(model)), **parts)
    return bg, info
