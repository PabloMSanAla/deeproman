"""Memory-mapped store of projected cutouts (image + weight + offset).
Only the cutout is kept, never the original detector image."""
from __future__ import annotations
import json, os, shutil
import numpy as np


class CutoutStore:
    def __init__(self, workdir):
        self.dir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.index_path = os.path.join(workdir, "index.json")
        self.items = json.load(open(self.index_path)) if os.path.exists(self.index_path) else {}

    def has(self, uri):
        return uri in self.items

    def add(self, uri, res):
        k = len(self.items)
        h, w = res["img"].shape
        for name in ("img", "wht"):
            mm = np.lib.format.open_memmap(os.path.join(self.dir, f"{k:05d}_{name}.npy"), mode="w+",
                                           dtype=np.float32, shape=(h, w))
            mm[:] = res[name]
            mm.flush()
            del mm
        self.items[uri] = dict(k=k, x0=int(res["x0"]), y0=int(res["y0"]), h=h, w=w)
        json.dump(self.items, open(self.index_path, "w"))

    def info(self, uri):
        return self.items[uri]

    def img(self, uri):
        return np.load(os.path.join(self.dir, f"{self.items[uri]['k']:05d}_img.npy"), mmap_mode="r")

    def wht(self, uri):
        return np.load(os.path.join(self.dir, f"{self.items[uri]['k']:05d}_wht.npy"), mmap_mode="r")

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)
