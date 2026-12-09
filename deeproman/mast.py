"""Streaming of L2 Roman images from MAST (no files written by us)."""
from __future__ import annotations
import hashlib, os, random, threading, time
from concurrent.futures import ThreadPoolExecutor
import roman_datamodels as rdm
from astroquery import log as _aq_log
from astroquery.mast import MastMissions
from .progress import write

_aq_log.setLevel("WARNING")  # silence the per-thread 'MAST API token accepted' INFO line

_local = threading.local()

# MAST hands out presigned S3 URLs that are valid for only a few seconds, so under load a request can
# arrive after expiry (HTTP 403, surfacing as FileNotFoundError). Such failures are transient: fetching
# a fresh URL and retrying fixes them.
NET_ERRORS = (OSError, ConnectionError, TimeoutError)  # FileNotFoundError and requests errors are OSErrors
try:
    import aiohttp
    NET_ERRORS += (aiohttp.ClientError,)
except ImportError:
    pass


def with_retry(fn, name="", tries=6, base=2.0):
    """Call fn(); on a network error wait (exponential backoff + jitter) and call it again.
    fn must obtain a fresh URL on every call. Only the error type is logged (URLs carry tokens)."""
    for k in range(tries):
        try:
            return fn()
        except NET_ERRORS as e:
            if k == tries - 1:
                raise
            wait = base * 2 ** k * (0.5 + random.random())
            write(f"  retry {k + 1}/{tries - 1} in {wait:.0f}s after {type(e).__name__} ({name.split('/')[-1]})")
            time.sleep(wait)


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
    tree = with_retry(lambda: _client().get_product(uri=wcs_uri(uri)), uri).tree["roman"]
    w = tree["wcs_l2"]
    (xl, xu), (yl, yu) = [(i.lower, i.upper) for i in w.bounding_box.intervals.values()]
    shape = (int(round(yu - yl)), int(round(xu - xl)))
    return w, dict(tree["meta"]["wcsinfo"]), shape


def open_wcs_meta(uri: str):
    """(gwcs L2 WCS, meta dict) from the small *_wcs.asdf product."""
    tree = with_retry(lambda: _client().get_product(uri=wcs_uri(uri)), uri).tree["roman"]
    return tree["wcs_l2"], tree["meta"]


def open_model(uri: str):
    """Lazily open an L2 model; arrays are fetched on first access."""
    return rdm.open(_client().get_product(uri=uri))


def prefetch(uris, fn, workers=8, ahead=16):
    """Yield (uri, fn(model)) in order, running up to `ahead` downloads concurrently."""
    def job(u):
        # open + array loading + projection are retried as a unit: array reads stream lazily and can hit the same error
        return u, with_retry(lambda: fn(open_model(u)), u)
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
