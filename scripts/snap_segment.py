#!/usr/bin/env python
"""Run RectoSnap on a surface volume (remote open-data path or local .npy/.zarr) and write outputs.

Example:
  python scripts/snap_segment.py --surface-volume PHerc0172/segments/<seg>/surface-volumes/7.91um-53keV-volume-20241024131838.zarr \
      --crop 5000 6000 512 512 --out results/w062_crop

Writes offset.tif (float32 layers, add to the middle layer), abstain.tif (uint8), confidence.tif (float32).
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, tifffile
from zarr_http import RemoteZarr
from recto_snap import snap, SnapParams

ap = argparse.ArgumentParser()
ap.add_argument("--surface-volume", required=True, help="path inside the open-data bucket, or a local .npy of shape (L,H,W)")
ap.add_argument("--crop", nargs=4, type=int, metavar=("ROW", "COL", "HEIGHT", "WIDTH"))
ap.add_argument("--recto-side", type=int, default=1, choices=[1, -1])
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.surface_volume.endswith(".npy"):
    vol = np.load(a.surface_volume)
    if a.crop:
        r, c, h, w = a.crop
        vol = vol[:, r:r + h, c:c + w]
else:
    z = RemoteZarr(a.surface_volume, 0)
    r, c, h, w = a.crop if a.crop else (0, 0, z.shape[1], z.shape[2])
    vol = z.read(0, z.shape[0], r, r + h, c, c + w)
p = SnapParams(recto_side=a.recto_side)
res = snap(vol, p)
os.makedirs(a.out, exist_ok=True)
tifffile.imwrite(os.path.join(a.out, "offset.tif"), res["offset"])
tifffile.imwrite(os.path.join(a.out, "abstain.tif"), res["abstain"].astype(np.uint8) * 255)
tifffile.imwrite(os.path.join(a.out, "confidence.tif"), res["confidence"])
print(f"wrote {a.out}: {vol.shape[1]}x{vol.shape[2]} px, abstained {res['abstain'].mean():.1%}, median offset {np.median(res['offset']):.2f} layers")
