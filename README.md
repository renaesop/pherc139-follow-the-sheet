# Following the sheet from A on PHerc. 139

The w046 mesh crosses a dark gap near three locations [reported by ElaiWK](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-7949151883). Two separate grids cover 7.81 mm² total. They follow the sheet near A across three windows and leave the published mesh unchanged. The earlier tracker lost the third site. The figure shows the new transverse tracker on that site.

![A native XY section at site 3 and CT texture sampled on three surfaces](preview.png)

## Inspect the two patches

Download **pherc0139-joined-from-a.tifxyz** for sites 1–2 and **pherc0139-tilted-third.tifxyz** for site 3. Each folder contains float32 TIFFs for X, Y, Z and a metadata file for PHerc0139 scan 20250728140407, at 9.362 µm. Missing positions use −1 in all channels. Open **viewer.html** locally to compare each surface on 15 native sections per site. Switch to Site 3 to examine the new patch.

The first two fits intersect. They contribute **one 4.91 mm² grid** with 53,950 valid vertices and 53,365 valid quads. The joined grid has one connected component, no orphan vertices, and 719 samples below CT 75. Every valid vertex meets the [peer distance criterion](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-7998862326) for turn 42 among turns 40–47. Median distance is 16.48 µm and the 95th percentile is 24.06 µm. The peer reconstruction uses the same scan and was consulted during development. This measures local agreement. Physical identity, improved fiber readability and ink recovery remain unverified.

## Fitting sites 1 and 2

The local chart uses the published A and B coordinates and surface normals on w045 and w046. Only the first five projected w046 columns supply depth seeds. A dynamic program tracks the M7 face with a one-voxel step constraint along each row and three passes of lateral regularization. A second pass searches within 2.75 voxels for tissue, with a quadratic cost for straying from the face. The fit never consumes the turn labels. A post-fit check uses Andreas Hadjinicolaou’s turn meshes.

| Window | Points | Below CT 75 on w046 | On new fit | On peer 42 | Pass distance test on w046 → fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 expanded | 31,581 | 14,843 | 377 | 1,296 | 9,750 → 31,581 |
| 2 expanded | 30,250 | 16,140 | 494 | 1,898 | 3,375 → 30,250 |
| 3 tilted | 29,403 | 10,808 | 1,942 | 6,645 | 2,436 → 29,302 |

The first two windows overlap. Do not add their counts to estimate independent coverage. Threshold counts are placement checks. The algorithm explicitly seeks tissue, which favors a brighter result. A close match to a peer mesh alone cannot validate a surface. See [65 and 85 cutoffs](proof/wide.json), [alternative fits](proof/samples.json) and [full turn comparisons](proof/turns.json).

## Recovering the third site

The former chart missed 265 projections. On the positive outer strip the former tracker matched a different turn at 2,554 of 4,872 samples. The original trial tables preserve these failures. The new chart covers a different footprint. Comparisons within each row above use matching rays.

1. Estimate the tilt from the median depth of the first five w046 columns across 25 central rows. Rotate the sampling frame about the A–B axis by 23.8 degrees. All 121 × 243 rays now intersect w046.
2. Follow the M7 response in the seven central rows. Extend outwards on both sides. Compare CT and M7 depth profiles against earlier rows at offsets 1, 4 and 8, using the local slope to predict the next depth.
3. Sample nearby tissue. A small, smoothed correction uses the native CT. The resulting 29,403 points form a separate 2.89 mm² TIFXYZ grid. Its bounding box does not intersect the joined grid.

On the same tilted rays the old tracker matched another turn with confidence at 4,789 points. The updated tracker has zero such matches, with 101 points still uncertain. I checked all 29,040 cell centers using the upstream spiral-fitting reader. The native VC3D GUI remains untested.

**Limits.** I consulted distances to the peer reconstruction when choosing parameters. The estimator does not read those surfaces. The comparison uses the same CT and cannot establish physical sheet identity. After freezing the estimator, I extended the window by eight positions at each side and at the far end. On the additional 4,984 samples, 4,945 met the criterion for turn 42 and 39 remained uncertain. Those samples are excluded from the exported grids and area. This local experiment does not demonstrate readable text, independent adoption or performance on other scrolls.

**Join check.** In the first chart, 6,499 rays hit both surfaces. Their median absolute difference was 0.062 voxels and the 95th percentile 0.448. Seventeen exceeded two voxels. The largest was 3.658. Weights in the overlap are squared distances from each boundary. Both possible triangulations preserved coverage and changed joined depth by at most 0.089 voxels. The check rejects disconnected grids, competing depths more than four voxels apart and a 95th percentile over one. [Overlap](proof/overlap.json) · [Joined grid](proof/seam.json)

## Repeat the experiment

Python 3.12 on CPU. Use a new directory and allow roughly 1 GB of disk space for dependencies, scan blocks and outputs. The first run downloads pinned public files. Later runs reuse the checked cache. No credentials are required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python sh replay.sh
```

The replay checks 160 scan objects and 34 peer files, fits three central windows, tests side strips and 40 additional positions beyond each span, then checks and joins the two larger fits. It also fits the tilted third site, reproduces seven tables and checks all six TIFF channels within 0.001 voxels. A mismatch stops the run. The development and outer checks share a scan. No extrapolation to other scrolls is intended.

For a separate [villa spiral-fitting reader](https://github.com/ScrollPrize/villa/tree/71b92c0c0fd64c5b4bd573a59c651540c63af160/spiral-fitting) check, use its Python environment with torch, einops, tifffile and Pillow. After the replay, set PYTHONPATH to that spiral-fitting directory and run `python villa_check.py results/pherc0139-joined-from-a.tifxyz` and repeat for the tilted third grid. The [recorded check](proof/reader-pherc0139-joined-from-a.json) round-tripped all coordinates, all valid cell centers and rejected 29,579 invalid cells. Native VC3D was not tested.

Prepared by chubboy with OpenAI Codex assistance in development, validation and writing. [Data attribution and licenses](DATA.md).
