#!/usr/bin/env python
"""Check which way the layer axis of a surface volume runs, and which way the mesh normal points.

1. Sample the 3D scan along +normal and -normal of the tifxyz mesh and correlate with the
   surface-volume layers. The sign with high correlation tells the layer direction.
2. Compare the mesh normal with the outward radial direction from the scroll's axis.
If layers increase against an outward normal, increasing layer index goes toward the scroll
axis, so the recto (inner) face is the high-index face of the sheet.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, tifffile
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates
from zarr_http import RemoteZarr, BUCKET
import urllib.request

SEG = "PHerc0172/segments/20250917143559-w062_20250917143559205_flatboi"
MESH = SEG + "/mesh/20250917143559-on-20241024131838-7.91um.tifxyz"
VOL = "PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr"
SV = SEG + "/surface-volumes/7.91um-53keV-volume-20241024131838.zarr"

os.makedirs("data/PHerc0172_w062", exist_ok=True)
for f in "xyz":
    fn = f"data/PHerc0172_w062/{f}.tif"
    if not os.path.exists(fn):
        urllib.request.urlretrieve(f"{BUCKET}/{MESH}/{f}.tif", fn)
x, y, z = [tifffile.imread(f"data/PHerc0172_w062/{c}.tif").astype(float) for c in "xyz"]
valid = x > 0
H, W = x.shape
gy, gx = np.arange(H) * 20.0, np.arange(W) * 20.0
fx, fy, fz = [RegularGridInterpolator((gy, gx), np.where(valid, a, np.nan), bounds_error=False, fill_value=np.nan) for a in (x, y, z)]

R0, C0, N = 5000, 6000, 256
stack = RemoteZarr(SV, 0).read(0, 33, R0, R0 + N, C0, C0 + N).astype(float)
rr, cc = np.meshgrid(np.arange(R0, R0 + N), np.arange(C0, C0 + N), indexing="ij")
pts = np.stack([rr.ravel(), cc.ravel()], -1)
P = np.stack([fz(pts), fy(pts), fx(pts)], -1)
e = 1.0
dr = np.stack([f(pts + [e, 0]) - f(pts - [e, 0]) for f in (fz, fy, fx)], -1)
dc = np.stack([f(pts + [0, e]) - f(pts - [0, e]) for f in (fz, fy, fx)], -1)
n = np.cross(dr, dc)
n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
ok = ~np.isnan(P[:, 0]) & ~np.isnan(n[:, 0])

vol = RemoteZarr(VOL, 0)
lo = np.floor(np.nanmin(P[ok] - 20, axis=0)).astype(int)
hi = np.ceil(np.nanmax(P[ok] + 20, axis=0)).astype(int)
cube = vol.read(*sum([[int(lo[i]), int(hi[i]) + 1] for i in range(3)], [])).astype(float)
m = ok.reshape(N, N)
for sign in (+1, -1):
    samp = np.stack([map_coordinates(cube, (P + sign * (l - 16) * n - lo).T, order=1, cval=np.nan) for l in range(33)]).reshape(33, N, N)
    print(f"layers sampled along {'+' if sign > 0 else '-'}normal: mean correlation with surface-volume layers = {np.nanmean([np.corrcoef(samp[l][m], stack[l][m])[0, 1] for l in range(33)]):.3f}")

# scroll axis from the centroid of a downsampled slice
v3 = RemoteZarr(VOL, 3)
zs = int(np.median(z[valid])) // 8
s = v3.read(zs, zs + 1, 0, v3.shape[1], 0, v3.shape[2])[0]
ys, xs = np.nonzero(s > 0)
Pm = np.stack([z, y, x], -1)
dr = np.gradient(Pm, axis=0); dc = np.gradient(Pm, axis=1)
nm = np.cross(dr, dc); nm /= np.linalg.norm(nm, axis=-1, keepdims=True) + 1e-9
rad = np.stack([np.zeros_like(x), y - ys.mean() * 8, x - xs.mean() * 8], -1)
rad /= np.linalg.norm(rad, axis=-1, keepdims=True) + 1e-9
dot = (nm * rad).sum(-1)
print(f"mesh normal points outward (away from scroll axis) at {np.mean(dot[valid] > 0):.1%} of valid vertices")
