"""Uniform progress bars. Disabled automatically when stderr is not a terminal (e.g. log files)."""
from tqdm.auto import tqdm

_FMT = "{desc:<28} {percentage:3.0f}%|{bar:28}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"


def bar(iterable=None, desc="", total=None, **kw):
    kw.setdefault("leave", False)
    kw.setdefault("disable", None)  # None -> off when not a TTY
    kw.setdefault("bar_format", _FMT)
    return tqdm(iterable, desc=desc, total=total, **kw)


def write(msg):
    tqdm.write(msg)
