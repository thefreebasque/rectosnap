#!/usr/bin/env python
"""Evaluate RectoSnap on PHerc0172 segments that were rendered from two independent scans.

The snap is computed on the 2024 scan's surface volume. The reference is the recto face
measured on the Dec 2026 scan's surface volume of the same segment (same pixel grid).
Baseline: the published surface, i.e. the middle layer of the stack.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from zarr_http import RemoteZarr
from recto_snap import snap, reference_recto, SnapParams

SCAN_A = "7.91um-53keV-volume-20241024131838"
SCAN_B = "7.91um-53keV-volume-20261206143101"


def crops_for(shape, n, size, seed=0):
    rng = np.random.default_rng(seed)
    H, W = shape[1], shape[2]
    return [(int(rng.integers(0, max(H - size, 1))), int(rng.integers(0, max(W - size, 1)))) for _ in range(n)]


def evaluate_segment(seg, n_crops=4, size=512, seed=0):
    base = f"PHerc0172/segments/{seg}/surface-volumes/"
    A = RemoteZarr(base + SCAN_A + ".zarr", 0)
    B = RemoteZarr(base + SCAN_B + ".zarr", 0)
    rows = []
    for (r0, c0) in crops_for(A.shape, n_crops, size, seed):
        a = A.read(0, A.shape[0], r0, r0 + size, c0, c0 + size)
        b = B.read(0, B.shape[0], r0, r0 + size, c0, c0 + size)
        res = snap(a, SnapParams())
        ref = reference_recto(b, SnapParams())
        ctr = a.shape[0] // 2
        m = (a[ctr] > 0) & (b[ctr] > 0) & ~np.isnan(ref)
        if m.sum() < 1000:
            continue
        e = np.abs(ctr + res["offset"] - ref)[m]
        e0 = np.abs(ctr - ref)[m]
        rows.append(dict(segment=seg, row=r0, col=c0, pixels=int(m.sum()),
                         abstain=float(res["abstain"][m].mean()),
                         snap_median=float(np.median(e)), snap_w1=float(np.mean(e <= 1)), snap_w2=float(np.mean(e <= 2)),
                         base_median=float(np.median(e0)), base_w1=float(np.mean(e0 <= 1)), base_w2=float(np.mean(e0 <= 2)),
                         median_shift=float(np.median(res["offset"][m]))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--crops", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", default="results/eval.json")
    a = ap.parse_args()
    rows = []
    t = time.time()
    for seg in a.segments:
        rows += evaluate_segment(seg, a.crops, a.size)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    print(f"{'segment':52s} {'crop':>11s} {'abst':>5s} | {'snap med':>8s} {'<=1vx':>6s} {'<=2vx':>6s} | {'base med':>8s} {'<=1vx':>6s} {'<=2vx':>6s}")
    for r in rows:
        print(f"{r['segment'][:52]:52s} {r['row']:5d},{r['col']:5d} {r['abstain']:5.2f} | {r['snap_median']:8.2f} {r['snap_w1']:6.3f} {r['snap_w2']:6.3f} | {r['base_median']:8.2f} {r['base_w1']:6.3f} {r['base_w2']:6.3f}")
    if rows:
        w = np.array([r["pixels"] for r in rows], float)
        agg = {k: float(np.average([r[k] for r in rows], weights=w)) for k in rows[0] if k not in ("segment", "row", "col", "pixels")}
        print("weighted mean:", json.dumps({k: round(v, 3) for k, v in agg.items()}))
    print(f"{len(rows)} crops in {time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
