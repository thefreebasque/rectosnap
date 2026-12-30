"""RectoSnap: move a published surface (segment) onto the recto face of its papyrus sheet.

Input is a *surface volume*: the stack of CT slices that VC3D renders on both sides of a
tifxyz segment, shape (L, H, W), with the segment itself on the middle layer L // 2.
Working in this frame means no 3D volume download and no normal estimation: moving a
pixel by d layers along the stack is exactly moving the vertex by d voxels along the
mesh normal.

Layer direction. For the published PHerc0172 surface volumes, increasing layer index
runs *against* the tifxyz grid normal, and the grid normal points away from the scroll
axis (checked in scripts/check_layer_direction.py). The recto (inner, written) face is
the side of the sheet facing the scroll axis, so it is the *high-index* face of the
sheet's bright band. ``recto_side`` makes this explicit so other scrolls can be checked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter, uniform_filter


@dataclass
class SnapParams:
    spatial_window: int = 9
    profile_sigma: float = 1.0
    max_peak_dist: int = 4
    max_face_steps: int = 8
    smooth_offset_sigma: float = 2.0
    max_jump: float = 2.5
    min_contrast: float = 4.0
    recto_side: int = +1


def _prep(vol: np.ndarray, p: SnapParams) -> np.ndarray:
    v = uniform_filter(vol.astype(np.float32), size=(1, p.spatial_window, p.spatial_window))
    return gaussian_filter1d(v, p.profile_sigma, axis=0)


def _parab(ym1, y0, yp1):
    d = ym1 - 2 * y0 + yp1
    safe = np.where(np.abs(d) > 1e-9, d, 1)
    off = np.where(np.abs(d) > 1e-9, 0.5 * (ym1 - yp1) / safe, 0.0)
    return np.clip(off, -1, 1)


def sheet_peak(P: np.ndarray, center: int, maxd: int) -> np.ndarray:
    """Index of the local density maximum nearest the surface (within maxd layers)."""
    L = P.shape[0]
    ismax = np.zeros(P.shape, bool)
    ismax[1:-1] = (P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:])
    dist = np.abs(np.arange(L) - center)[:, None, None]
    cand = np.where(ismax & (dist <= maxd), dist, 999)
    k = cand.argmin(0)
    found = cand.min(0) < 999
    fallback = P[center - maxd : center + maxd + 1].argmax(0) + center - maxd
    return np.where(found, k, fallback)


def face_from_peak(P: np.ndarray, k: np.ndarray, side: int, maxstep: int) -> np.ndarray:
    """First extremum of the layer-derivative on one side of the peak (the sheet face)."""
    G = np.gradient(P, axis=0)
    L = P.shape[0]
    best = np.full(k.shape, np.nan, np.float32)
    for step in range(1, maxstep + 1):
        j = k + side * step
        jj = np.clip(j, 1, L - 2)
        g0 = np.take_along_axis(G, jj[None], 0)[0]
        gp = np.take_along_axis(G, (jj - 1)[None], 0)[0]
        gn = np.take_along_axis(G, (jj + 1)[None], 0)[0]
        ext = ((g0 <= gp) & (g0 < gn)) if side > 0 else ((g0 >= gp) & (g0 > gn))
        take = ext & (j >= 1) & (j <= L - 2) & np.isnan(best)
        best = np.where(take, jj + _parab(gp, g0, gn), best)
    return best


def snap(vol: np.ndarray, p: SnapParams = SnapParams()) -> dict:
    """Per-pixel offset (layers = voxels) from the middle layer to the recto face."""
    L = vol.shape[0]
    center = L // 2
    P = _prep(vol, p)
    k = sheet_peak(P, center, p.max_peak_dist)
    face = face_from_peak(P, k, p.recto_side, p.max_face_steps)
    raw = face - center
    missing = np.isnan(raw)
    filled = np.where(missing, 0.0, raw).astype(np.float32)
    reg = gaussian_filter(median_filter(filled, size=5), p.smooth_offset_sigma)
    local_med = median_filter(filled, size=9)
    jump = np.abs(filled - local_med) > p.max_jump
    peak_val = np.take_along_axis(P, k[None], 0)[0]
    faint = (peak_val - P.min(0)) < p.min_contrast
    abstain = missing | jump | faint
    offset = np.where(abstain, reg, filled)
    contrast = np.clip((peak_val - P.min(0)) / 40.0, 0, 1)
    confidence = np.where(abstain, 0.0, contrast).astype(np.float32)
    return {
        "offset": offset.astype(np.float32),
        "raw_offset": raw.astype(np.float32),
        "abstain": abstain,
        "confidence": confidence,
        "center": center,
    }


def reference_recto(vol: np.ndarray, p: SnapParams = SnapParams()) -> np.ndarray:
    """Recto layer position measured on an independent scan of the same segment."""
    L = vol.shape[0]
    P = _prep(vol, p)
    k = sheet_peak(P, L // 2, p.max_peak_dist)
    return face_from_peak(P, k, p.recto_side, p.max_face_steps)
