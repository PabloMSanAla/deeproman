"""Configuration: shipped config.yaml  <  --config file  <  command-line flags."""
from __future__ import annotations
import copy, hashlib, json, os
import yaml

from . import bgmodel
from .rosalia_bg import COMPONENTS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(HERE, "config.yaml")
KERNELS = ("square", "gaussian", "point", "turbo", "lanczos2", "lanczos3")


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict) and v:
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load(path=None, overrides=None):
    """Shipped defaults, then `path` (optional), then `overrides` ({"a.b.c": value}, None values skipped)."""
    cfg = yaml.safe_load(open(DEFAULT_PATH))
    if path:
        _merge(cfg, yaml.safe_load(open(path)) or {})
    for dotted, v in (overrides or {}).items():
        if v is None:
            continue
        d = cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            d = d[p]
        d[leaf] = v
    return validate(cfg)


def validate(cfg):
    p = cfg["projection"]
    if p["kernel"] not in KERNELS:
        raise ValueError(f"projection.kernel must be one of {KERNELS}, got {p['kernel']!r}")
    if not 0 < float(p["pixfrac"]) <= 1:
        raise ValueError(f"projection.pixfrac must be in (0, 1], got {p['pixfrac']}")
    if not 0 <= float(cfg["skymatch"]["min_sky_frac"]) <= 1:
        raise ValueError("skymatch.min_sky_frac must be in [0, 1]")
    if int(cfg["masking"]["max_size"]) < 256:
        raise ValueError("masking.max_size must be >= 256")
    it = cfg["iterations"]
    if int(it["n"]) < 1:
        raise ValueError("iterations.n must be >= 1")
    bg = it["background"] if isinstance(it["background"], list) else [it["background"]]
    it["background"] = [bg[min(i, len(bg) - 1)] for i in range(int(it["n"]))]  # one spec per iteration
    for spec in it["background"]:
        bgmodel.nterms(spec)  # raises on an unknown spec
    r = cfg["runtime"]
    if not 0 < float(r["mem_fraction"]) <= 0.9:
        raise ValueError("runtime.mem_fraction must be in (0, 0.9]")
    if r["combine_gb"] is not None and float(r["combine_gb"]) <= 0:
        raise ValueError("runtime.combine_gb must be > 0 or null")
    comp = cfg["rosalia"]["components"]
    if not comp or set(comp) - set(COMPONENTS):
        raise ValueError(f"rosalia.components must be a non-empty subset of {COMPONENTS}, got {comp}")
    return cfg


def nc_params(cfg):
    """NoiseChisel keyword arguments (YAML lists -> tuples)."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in (cfg["masking"]["noisechisel"] or {}).items()}


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def science_hash(cfg, n_uris):
    """Hash of everything that changes the output (not runtime / paths)."""
    d = dict(n=n_uris, mosaic=cfg["mosaic"], projection=cfg["projection"], iterations=cfg["iterations"],
             masking=cfg["masking"], skymatch=cfg["skymatch"], combine=cfg["combine"])
    if "rosalia" in cfg["iterations"]["background"]:
        d["rosalia"] = {k: v for k, v in cfg["rosalia"].items() if k != "cache"}
    return _digest(d)


def projection_hash(cfg, n_uris, shape):
    """Identifies the projected cutouts: they depend only on the footprint and the projection settings."""
    return _digest(dict(n=n_uris, shape=list(shape), mosaic=cfg["mosaic"], projection=cfg["projection"]))


def dump(cfg, path):
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)
