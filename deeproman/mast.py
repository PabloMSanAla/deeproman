"""Streaming of L2 Roman images from MAST (no files written by us)."""
from __future__ import annotations
import hashlib, os, threading
from concurrent.futures import ThreadPoolExecutor
import roman_datamodels as rdm
from astroquery import log as _aq_log
from astroquery.mast import MastMissions

_aq_log.setLevel("WARNING")  # silence the per-thread 'MAST API token accepted' INFO line

_local = threading.local()


def read_uris(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def uri_list_hash(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def filter_of(uri: str) -> str:
    return uri.split("/")[-1].split("_")[3].upper()  # ..._wfi01_f213_cal.asdf


def _client():
    # one MastMissions per thread; token comes from the environment only
    if not hasattr(_local, "m"):
        token = os.environ["MAST_API_TOKEN"]
        m = MastMissions(mission="roman")
        m.login(token=token)
        _local.m = m
    return _local.m


def wcs_uri(uri: str) -> str:
    """The light-weight companion product holding only meta + WCS."""
    return uri.replace("_cal.asdf", "_wcs.asdf")


def open_wcs(uri: str):
    """Fetch the small *_wcs.asdf product. Returns (gwcs L2 WCS, wcsinfo dict, shape (ny, nx))."""
    tree = _client().get_product(uri=wcs_uri(uri)).tree["roman"]
    w = tree["wcs_l2"]
    (xl, xu), (yl, yu) = [(i.lower, i.upper) for i in w.bounding_box.intervals.values()]
    shape = (int(round(yu - yl)), int(round(xu - xl)))
    return w, dict(tree["meta"]["wcsinfo"]), shape


def open_model(uri: str):
    """Lazily open an L2 model; arrays are fetched on first access."""
    return rdm.open(_client().get_product(uri=uri))


def prefetch(uris, fn, workers=8, ahead=16):
    """Yield (uri, fn(model)) in order, running up to `ahead` downloads concurrently."""
    def job(u):
        return u, fn(open_model(u))
    with ThreadPoolExecutor(workers) as ex:
        futs = []
        it = iter(uris)
        for u in it:
            futs.append(ex.submit(job, u))
            if len(futs) >= ahead:
                break
        while futs:
            r = futs.pop(0).result()
            nxt = next(it, None)
            if nxt is not None:
                futs.append(ex.submit(job, nxt))
            yield r
