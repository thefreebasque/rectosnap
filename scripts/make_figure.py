#!/usr/bin/env python
"""Side-by-side figure: cross-sections through the surface-volume stack, published surface vs RectoSnap."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from zarr_http import RemoteZarr
from recto_snap import snap, reference_recto

seg = sys.argv[1] if len(sys.argv) > 1 else "20250917143559-w062_20250917143559205_flatboi"
r0, c0, H, W = 5000, 6000, 512, 512
base = f"PHerc0172/segments/{seg}/surface-volumes/"
A = RemoteZarr(base + "7.91um-53keV-volume-20241024131838.zarr", 0).read(0, 33, r0, r0 + H, c0, c0 + W)
B = RemoteZarr(base + "7.91um-53keV-volume-20261206143101.zarr", 0).read(0, 33, r0, r0 + H, c0, c0 + W)
res = snap(A)
ref = reference_recto(B)
pos = 16 + res["offset"]

fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1.3, 1.1])
for i, (V, name) in enumerate([(A, "2024 scan (input to the snap)"), (B, "Dec 2026 scan (independent reference)")]):
    for j, col in enumerate([128, 384]):
        ax = fig.add_subplot(gs[i, j])
        xs = np.arange(W)
        ax.imshow(V[:, :, col], cmap="gray", aspect="auto", extent=[0, W, 32, 0])
        ax.axhline(16, color="tab:red", lw=1.2, label="published surface (middle layer)")
        ax.plot(xs, pos[:, col], color="tab:cyan", lw=1.0, label="RectoSnap (from 2024 scan)")
        if i == 1:
            ax.plot(xs, ref[:, col], color="yellow", lw=0.7, ls="--", label="recto face measured on 2026 scan")
        ax.set_ylim(30, 2)
        ax.set_title(f"{name}, cross-section at column {col}")
        ax.set_ylabel("layer (1 layer = 7.91 µm)")
        if i == 0 and j == 0:
            ax.legend(loc="lower right", fontsize=8)
        if i == 1 and j == 0:
            ax.legend(loc="lower right", fontsize=8)
ax = fig.add_subplot(gs[0, 2]); ax.imshow(A[16], cmap="gray"); ax.set_title("2024 scan, middle layer (published surface)")
ax = fig.add_subplot(gs[1, 2]); im = ax.imshow(res["offset"], cmap="coolwarm", vmin=-4, vmax=6); ax.set_title("RectoSnap offset (layers); grey = abstained")
plt.colorbar(im, ax=ax, fraction=0.046)

# resampled layers: image at the snapped depth vs the middle layer
from scipy.ndimage import map_coordinates
def layer_at(V, depth):
    rr, cc = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    return map_coordinates(V.astype(np.float32), [depth, rr, cc], order=1)
for j, (img, title) in enumerate([
    (layer_at(B, np.full((H, W), 16.0)), "2026 scan sampled on the published surface"),
    (layer_at(B, pos), "2026 scan sampled at the RectoSnap depth"),
    (layer_at(B, np.where(np.isnan(ref), 16, ref)), "2026 scan sampled at its own recto face"),
]):
    ax = fig.add_subplot(gs[2, j]); ax.imshow(img, cmap="gray"); ax.set_title(title)
m = (A[16] > 0) & (B[16] > 0) & ~np.isnan(ref)
e = np.abs(pos - ref)[m]; e0 = np.abs(16 - ref)[m]
fig.suptitle(f"PHerc0172 {seg}, crop rows {r0}-{r0+H}, cols {c0}-{c0+W}\n"
             f"within 1 voxel of the recto face seen in the 2026 scan: published surface {np.mean(e0<=1):.1%}, RectoSnap {np.mean(e<=1):.1%}"
             f"  |  median error {np.median(e0):.2f} vs {np.median(e):.2f} voxels", fontsize=13)
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
out = f"figures/rectosnap_{seg[:14]}_{r0}_{c0}.png"
plt.savefig(out, dpi=85)
print(out)
