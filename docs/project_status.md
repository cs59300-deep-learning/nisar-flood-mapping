# Project status summary

**As of 5 Dec 2026.** Written from the state of `main` (commit `1aa3ad1`) plus the two research-question branches that are not merged yet (`feat/24-rq2-splits`, `feat/23-polarisation-ablation`). Numbers are copied from the reports in the repo, not recomputed, and each section says where to find the source.

## In one paragraph

We asked whether a flood model trained on Sentinel-1 (C-band) carries over to NISAR (L-band) over the Central Amazon. The data side is finished: a 320-chip NISAR set, a 55-chip hand-labelled gold set with measured labeller agreement, and a terrain-only baseline. Both source models (U-Net with ResNet50 and with MaxViT-base) are trained and scored. The first three research results are in. **Zero-shot, there is no transfer gap:** both models score higher on NISAR than on their own test split, most likely because the NISAR scene is easier. **A single dB threshold ties the best zero-shot model.** **Fine-tuning on five NISAR chips is enough for the CNN to catch the transformer.** The write-up still has to deal with several caveats (one scene, one date, single-seed checkpoints) and with a few documents that are out of date.

## Workstreams

| area | what exists | where | status |
|---|---|---|---|
| Data pipeline | NISAR GCOV to dB GeoTIFF chips, validity mask, 320-chip set with a 20-chip QA sheet | `data/`, `src/nisar_flood/pipeline/`, `docs/validity_mask.md` | on `main` |
| Reference layers | Manaus gauge series, canopy-corrected HAND terrain, published wetland layer | `data/gauge/`, `docs/evidence/`, `src/nisar_flood/groundtruth/` | on `main` |
| Gold labels | 55 hand-labelled chips (class 1 water, 0 non-water, 2 excluded suspected flooded vegetation, -1 no data), labelling protocol, QGIS tooling | `data/labels/`, `docs/labelling_protocol.md` | on `main` |
| Label quality | inter-annotator agreement on five calibration chips | `docs/evidence/calibration_agreement.md` | on `main` |
| Source models | dataloader, IoU metric, masked CE + Dice loss, ResNet50 and MaxViT training | `src/nisar_flood/`, `reports/unet_*_seed0/`, notebooks 01 to 03 | on `main` |
| RQ1 zero-shot | evaluation notebook, paired comparison, failure figures | `reports/zero_shot/`, notebook 05 | on `main` |
| RQ2 fine-tuning | 35-chip pool and 20-chip test split, fine-tuning curve for both arms | `reports/rq2_finetune_*/` | **branch `feat/24-rq2-splits`, not merged** |
| RQ3 polarisation | VV/VH swap ablation | `docs/findings/rq3_polarisation_ablation.md` | **branch `feat/23-polarisation-ablation`, not merged** |

Git history shows the main contributors by area: Varun Teja Chundru on the gold set, the stage0 baseline, calibration agreement and the RQ2 and RQ3 experiments; Pushan Verma on the 320-chip set and most hand-labelled chips; Yashada Tembe and Nidhi Musale on hand-labelled chips, labelling PRs and the models and RQ1 notebook (Nidhi).

## Results so far

All scores are water IoU, per-chip mean, which is how Sen1Floods11 reports it.

### Source models (Sen1Floods11, `reports/unet_*_seed0/`)

| model | test | Bolivia | best epoch |
|---|---|---|---|
| U-Net + ResNet50 | 0.4291 | 0.4633 | 43 |
| U-Net + MaxViT-base | 0.4434 | 0.4503 | 46 |

One seed each. A gap of about 0.01 is within noise, so these two are not meaningfully different. Both sit above the published 0.3125 and 0.3524, but that comparison is against a different method (an FCN decoder), not a reproduction.

### Reference points on the NISAR gold set

| reference | value | source |
|---|---|---|
| Terrain-only rule (stage + HAND), no radar | 0.4318; best possible threshold 0.5516 | `docs/evidence/stage0_vs_gold.md` |
| Agreement between human labellers (ceiling for any model) | 0.827 over 30 pairs on 5 chips; 0.97 on a water-rich chip, 0.70 on a dry one | `docs/evidence/calibration_agreement.md` |

### RQ1: zero-shot on 55 NISAR chips (`reports/zero_shot/README.md`)

| method | paired per-chip mean (53 common chips) | 95% interval |
|---|---|---|
| U-Net + ResNet50 | 0.6675 | 0.582 to 0.748 |
| Otsu threshold on HH | 0.7281 | 0.645 to 0.802 |
| U-Net + MaxViT | 0.7666 | 0.694 to 0.829 |
| Tuned dB threshold (-12 dB, tuned on these labels) | 0.7668 | 0.699 to 0.827 |

- MaxViT beats ResNet50 by 0.099 (interval 0.056 to 0.147).
- A plain Otsu threshold beats the CNN.
- The tuned threshold and MaxViT are level (difference 0.0001). The threshold was chosen on these labels, so it is an optimistic bound.
- There is no transfer gap. The NISAR chips hold about 38% water against 12.5% in Sen1Floods11, so they are probably easier. These scores are not comparable with the Sen1Floods11 ones.
- Open water vs flooded vegetation cannot be scored, because flooded vegetation has no verified labels. A class-2 diagnostic is reported instead (`reports/class2_diagnostic/`): MaxViT calls 1.97% of those pixels water, ResNet50 0.30%. Those pixels also sit only 1.58 dB brighter than dry land in HH, with overlapping spreads, so the class is not separable on radiometry alone either.

### RQ2: fine-tuning curve, 20 held-out test chips (`feat/24-rq2-splits`)

| NISAR chips used | ResNet50 | MaxViT |
|---|---|---|
| 0 | 0.6326 | 0.7086 |
| 5 | 0.7117 | 0.7120 |
| 10 | 0.7086 | 0.7154 |
| 20 | 0.7169 | 0.7389 |
| 35 | 0.7285 | 0.7457 |

Five chips recover 83% of the CNN's total gain. The transformer is far ahead with no data, the arms are level at five chips, and the transformer pulls ahead again from twenty. The transformer is steadier across seeds once adapted, at about five times the compute.

### RQ3: polarisation (`feat/23-polarisation-ablation`)

Swapping the two input channels on Sentinel-1 test chips cuts IoU from 0.406 to 0.255 (a drop of 0.147). The model is therefore sensitive to which polarisation it is given. Because the swap is a harsher change than the real VV to HH change, and RQ1 found no positive gap, the finding does not assign any share of a NISAR loss to polarisation.

## What the results support

- Deep models are not needed for open water on this scene: one tuned threshold matches the best zero-shot model.
- The first handful of labelled NISAR chips matters far more than the rest.
- The label ceiling (0.83) is well above every score, so label noise does not yet cap the models.

## Limitations to state in the report

- **One scene, one date.** Everything NISAR comes from the 18 June 2026 granule. The four HH-only granules are not evaluated, because what fills the missing HV channel is undecided.
- **Single-seed source checkpoints** (seed 0). Differences below about 0.02 should not be read as effects.
- **Overlapping chips** inside one scene: the bootstrap intervals are probably too narrow.
- **Labels are partly modelled** (stage plus HAND). At least one chip (`005600_014000`) has large labelled water that is not visible in HH.
- **No flooded-vegetation score**, although it is a stated aim of the project.
- **Small evaluation sets:** 55 chips for RQ1, 20 for RQ2, five for labeller agreement.

## Out-of-date documents

All four items below are resolved as of 6 Dec 2026.

- ~~`README.md` still describes SegFormer with a MiT-B4 encoder as the primary model.~~ Rewritten around the two U-Net arms, with the fine-tuning sizes, the metric and a results summary corrected to what was run.
- ~~`docs/methods.md` is still the early draft with five open decisions.~~ Frozen. All five decisions are resolved against the code that implements them, and the eight places where the executed protocol differs from the draft are marked **Deviation**.
- ~~`reports/README.md` and `docs/README.md` do not list the newer reports and evidence files.~~ Both indexes rewritten.
- ~~The RQ2 and RQ3 reports are referenced from `reports/zero_shot/README.md` but do not exist on `main`.~~ Both branches merged (#77, #80).

The class-2 diagnostic quoted above was the last traceability gap and is now closed: `scripts/class2_diagnostic.py` recomputes it from the committed chips and both published checkpoints, with the figures in `reports/class2_diagnostic/`. Recomputing corrected MaxViT's share from 1.8% to 1.97%; ResNet50's 0.30% was right.

## Next steps

1. Merge the demo app (#82, approved) and rehearse it end to end twice, which is what #38 asks for. The app files are still 0 bytes on `main`; #82 fills them with the Streamlit pages, GeoTIFF export and comparison view that close #32 and #33.
2. Train more seeds of the source models and rerun RQ1 with the checkpoint rule fixed first. One seed per arm means the 0.014 difference between them on Sen1Floods11 is not interpretable.
3. Check the labels on the lowest-scoring chips, starting with `005600_014000`, which carries large labelled water with no dark return in HH.
4. Decide the channel-1 fill and evaluate the four HH-only granules as a sensitivity check.
5. Write the final report and presentation. The protocol, the deviations and the limitations to state are in `methods.md`; the figures are in `reports/`.

Done since the last revision: RQ2 (#24) and RQ3 (#23) merged (#77, #80); `README.md` and `methods.md` brought in line with what was run and the protocol frozen; flooded vegetation settled as a reported diagnostic rather than a score.
