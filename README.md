# RectoSnap: put published segment surfaces on the recto face

Draft entry for the Vesuvius Challenge monthly Progress Prizes (target: January 31, 2027). **Not published or submitted.**

## The problem

The [2026 open problems](https://scrollprize.org/2026_open_problems) name *approximate surface labels* as one of the main unwrapping bottlenecks, and suggest **label snapping**: "using the raw CT signal and local geometry to move approximate labels back onto the most plausible papyrus surface". Published segment meshes sit near the sheet but not on its recto (inner, written) face. Earlier community work (`snap_labels`, villa PR #2368, closed without merge) reported that only about a fifth to a quarter of label vertices were within 1 voxel of the recto face.

## What this does

RectoSnap works directly on the **surface volumes** that are already published for each segment: the stack of CT slices rendered on both sides of the segment, with the segment on the middle layer. For every pixel it:

1. averages the profile over a small in-plane window and smooths it along the layers,
2. finds the sheet's density peak nearest the middle layer,
3. walks toward the scroll axis to the sheet face, taken as the steepest drop of the profile (sub-layer, parabolic),
4. regularizes the offset field spatially and flags pixels where the profile is ambiguous, too faint, or jumps relative to its neighbours (`abstain.tif`).

It needs no GPU, no 3D volume download and no normal estimation. A 512x512 crop takes about 1 second on CPU.

Layer direction (checked by `scripts/check_layer_direction.py` on PHerc0172 w062): surface-volume layers increase against the mesh normal (correlation 0.94 vs 0.01), and the mesh normal points away from the scroll axis at 99.6% of vertices. So increasing layer index goes toward the axis, and the recto face is the high-index face. Other scrolls must be checked the same way before trusting `--recto-side`.

## Results so far

PHerc0172 segments are published as surface volumes from two independent scans (2024-10-24 and 2026-12-06) on the same pixel grid. The snap is computed on the 2024 scan only. The reference is the recto face measured on the 2026 scan. The baseline is the published surface (middle layer).

10 random 512x512 crops on 4 segments (`results/eval_first.json`):

| | median error | within 1 voxel | within 2 voxels |
|---|---:|---:|---:|
| Published surface | 2.41 vx | 22.3% | 42.7% |
| RectoSnap | 0.58 vx | 72.4% | 83.6% |

About 11% of pixels are flagged as abstained; their offsets are filled from neighbours. Two of the ten crops did clearly worse (about 42% within 1 voxel), which is the main thing to fix next.

Caveat: the reference uses the same face-finding rule, applied to a different scan. It shows the snap lands where an independent scan puts the face. It is not manual ground truth, and a shared bias in the rule would not show up.

![Side-by-side on PHerc0172 w062](figures/rectosnap_20250917143559_5000_6000.png)

## Usage

```bash
uv venv .venv && uv pip install --python .venv/bin/python numpy scipy tifffile imagecodecs matplotlib

# snap one crop of a published surface volume
.venv/bin/python scripts/snap_segment.py \
  --surface-volume PHerc0172/segments/20250917143559-w062_20250917143559205_flatboi/surface-volumes/7.91um-53keV-volume-20241024131838.zarr \
  --crop 5000 6000 512 512 --out results/w062_crop

# evaluate against the second scan
.venv/bin/python scripts/evaluate.py --segments 20250917143559-w062_20250917143559205_flatboi --crops 3

# figures and the layer-direction check
.venv/bin/python scripts/make_figure.py
.venv/bin/python scripts/check_layer_direction.py
```

## Layout

- `src/zarr_http.py`: reads crops of public Zarr v2 volumes over HTTP, with a disk cache in `data/cache/`
- `src/recto_snap.py`: the snapping method
- `scripts/snap_segment.py`: command-line tool, writes `offset.tif`, `abstain.tif`, `confidence.tif`
- `scripts/evaluate.py`: two-scan evaluation
- `scripts/make_figure.py`, `scripts/check_layer_direction.py`

## Still to do before a submission

- Look into the weak crops; tune abstention so bad snaps get flagged rather than kept.
- Compare against `snap_labels` (PR #2368) and the published snapped labels on the same segments.
- Write the snapped surface back as a tifxyz mesh (move each vertex along its normal by the offset), so VC3D can open it.
- Also write a recto-centred surface volume, and check whether ink visibility or ink-model output improves.
- Run on more PHerc0172 segments and on other scrolls, checking the layer direction on each.
- Add side-by-side figures on several segments, as the prize rules ask.

## License

MIT (see `LICENSE`). Input data is from the Vesuvius Challenge open data.
