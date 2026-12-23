# Sources and scope

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge — CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

[Official source and data terms](https://scrollprize.org/data) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), subject to individual notices. The numerical measurements, resampled section images and annotations derived from the data retain applicable source terms. No endorsement is implied. No changes were made to the published meshes. Raw files are not included.

All 160 object names are relative to https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/ and pinned by SHA-256 in input-hashes.json.

- Scan 20250728140407, 9.362 µm, masked CT, level 0.
- Surface response 20250728140407-surface-20260413222639-surface-m7-L0-th0.2, level 0.
- TIFXYZ grids 20260126000000-w045_2026012619, 20260325000000-w046_20260325 and 20260206000001-w047_2026020613, mapped onto 20250728140407 at T2. See files.json for exact paths.
- The six XYZ points in anchors.json were posted by [ElaiWK on December 22](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-7949151883) in the [villa discussion](https://github.com/ScrollPrize/villa/issues/3076). Three new plane bases were calculated for this review.

## Additional reference and changes

[Andreas Hadjinicolaou, PHerc. 139 unrolled](https://github.com/AndreasHad04/pherc139-unrolled/tree/3e55faef0383f9225eb16c963a368e5bf44f2552), turns 40–47, 16-voxel pitch. The mesh data and derived images retain CC BY-NC 4.0. The evaluation uses the author's MIT-licensed locate.py, with the [upstream notice](ref/LICENSE). [Interpretation and suggested thresholds](https://github.com/ScrollPrize/villa/issues/3076#issuecomment-7998862326). The public reconstruction was consulted during development. Neither the author nor the Vesuvius Challenge has verified this patch.

For this experiment, the source data were reprojected, sampled, combined into a new local grid and rendered. The public w046 mesh and reference turns were unchanged. The mesh, CT sections, image assets and derived data carry the source terms, separately from code. Source files are fetched from the original hosts and checked against pinned digests. The two grids used for fitting overlap. The combined mesh uses −1 in all three channels wherever no source covers a position.

The tilted third patch is an additional derivative from the same scan and M7 data, with the same attribution and data terms. The reference surfaces are downloaded for comparison only. The two exported grids do not overlap.
