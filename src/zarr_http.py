"""Minimal reader for public Zarr v2 OME-Zarr volumes on the Vesuvius open-data S3 bucket.

Only uncompressed or numcodecs-compressed uint8 volumes with "/" dimension separators
are needed here. Chunks are cached on disk so repeated crops cost no network.
"""
from __future__ import annotations

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


class RemoteZarr:
    def __init__(self, path: str, level: int = 0, cache_dir: str = "data/cache", base: str = BUCKET):
        self.url = f"{base}/{path.strip('/')}/{level}"
        self.cache = os.path.join(cache_dir, path.strip("/").replace("/", "__"), str(level))
        os.makedirs(self.cache, exist_ok=True)
        meta = json.loads(self._get(".zarray"))
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        self.fill = meta.get("fill_value") or 0
        self.compressor = meta.get("compressor")
        self.sep = meta.get("dimension_separator", ".")

    def _get(self, key: str) -> bytes | None:
        try:
            with urllib.request.urlopen(f"{self.url}/{key}", timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            raise

    def _chunk(self, idx: tuple[int, ...]) -> np.ndarray:
        name = self.sep.join(map(str, idx))
        fn = os.path.join(self.cache, name.replace("/", "_"))
        if os.path.exists(fn):
            raw = open(fn, "rb").read()
        else:
            raw = self._get(name)
            if raw is not None:
                with open(fn, "wb") as f:
                    f.write(raw)
        if raw is None:
            return np.full(self.chunks, self.fill, self.dtype)
        if self.compressor:
            import numcodecs

            raw = numcodecs.get_codec(self.compressor).decode(raw)
        arr = np.frombuffer(raw, self.dtype)
        return arr.reshape(self.chunks)

    def read(self, z0, z1, y0, y1, x0, x1, workers: int = 8) -> np.ndarray:
        """Read the box [z0:z1, y0:y1, x0:x1] (clipped to the volume)."""
        z0, y0, x0 = max(z0, 0), max(y0, 0), max(x0, 0)
        z1, y1, x1 = min(z1, self.shape[0]), min(y1, self.shape[1]), min(x1, self.shape[2])
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.fill, self.dtype)
        cz, cy, cx = self.chunks
        idx = [
            (i, j, k)
            for i in range(z0 // cz, (z1 - 1) // cz + 1)
            for j in range(y0 // cy, (y1 - 1) // cy + 1)
            for k in range(x0 // cx, (x1 - 1) // cx + 1)
        ]
        with ThreadPoolExecutor(workers) as ex:
            chunks = list(ex.map(self._chunk, idx))
        for (i, j, k), ch in zip(idx, chunks):
            gz0, gy0, gx0 = i * cz, j * cy, k * cx
            sz0, sy0, sx0 = max(gz0, z0), max(gy0, y0), max(gx0, x0)
            sz1, sy1, sx1 = min(gz0 + cz, z1), min(gy0 + cy, y1), min(gx0 + cx, x1)
            out[sz0 - z0 : sz1 - z0, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = ch[
                sz0 - gz0 : sz1 - gz0, sy0 - gy0 : sy1 - gy0, sx0 - gx0 : sx1 - gx0
            ]
        return out
