# Methods and fallback ladder

**Status: FROZEN, 6 December 2026.** This file now records what was run, not
what was planned. Every decision in section 0 is resolved, and each resolution
names the code or document that implements it.

**Freeze rule:** changes go in the Amendments log (section 7) with a date and a
reason, never as silent edits.

Section 4 marks the places where the executed protocol differs from the draft
protocol, under the heading **Deviation**. Those are the entries to read before
quoting any number from this project.

## 0. Decisions (resolved)

1. **Primary model — two arms, no baseline.** U-Net + ResNet50 (#19) and
   U-Net + MaxViT-base (#20), sharing one builder, one training loop and one
   metric. Neither is subordinate to the other; both are carried through RQ1,
   RQ2 and RQ3. `configs/unet_resnet50.yaml`, `configs/unet_maxvit.yaml`,
   `src/nisar_flood/models/builder.py`. The SegFormer MiT-B4 named in the
   original proposal was never trained.

2. **Channel mapping for NISAR — co-pol to co-pol.** HH is fed to the VV input
   slot and HV to the VH slot, matching co-polarised to co-polarised and
   cross-polarised to cross-polarised. `src/nisar_flood/datasets/nisar_chips.py`.
   The NISAR input is therefore *not* a channel swap, which is what makes the
   swap ablation in RQ3 a stress test rather than a replica of the zero-shot
   condition.

3. **Fine-tuning draws and holdout — nested and stratified.** 20 chips held
   out for test, 35 in the adaptation pool, subset sizes 0, 5, 10, 20 and 35,
   three seeds per size. Subsets are nested, so the n=5 chips are inside n=10
   and so on, and each is stratified by water fraction across four strata.
   `scripts/make_rq2_splits.py`, `data/labels/rq2_splits.json`,
   `docs/rq2_splits.md`.

4. **Regime definitions — not resolved, and not needed.** High and low water
   were never defined from the Manaus gauge series, because the open-water
   against flooded-forest split was never scored (see section 4, item 4). The
   NISAR evaluation is one granule on one date, so a regime split would have
   had one value regardless.

5. **Shared dB window — [-50, 1] dB, one function.** `preprocess_sar_db` in
   `src/nisar_flood/datasets/transforms.py` clips to [-50, 1] dB and rescales to
   [0, 1]. Both domains pass through that single function with no
   domain-specific statistics. NISAR additionally has a physical floor applied
   upstream, at -40 dB, when linear gamma-nought is converted to dB
   (`src/nisar_flood/pipeline/radiometry.py`, `docs/radiometry.md`). The floor
   sits inside the window, so it narrows the NISAR range rather than conflicting
   with it.

## 1. Research questions
- **RQ1 (zero-shot):** how much does a Sentinel-1-trained flood model lose when applied directly to NISAR?
- **RQ2 (adaptation):** how many labelled NISAR chips (0 / 5 / 10 / 20 / 35) are needed to recover performance?
- **RQ3 (cause):** how much of the gap is explained by wavelength (C vs L band) and how much by polarization (VV/VH vs HH/HV)?

RQ1 was posed as "for open water and flooded forest separately". Only open
water was scored; section 4, item 4 gives the reason.

## 2. Data
**Source: Sen1Floods11 v1.1, hand-labelled subset** (`docs/data_sources.md`). 446 chips (512 x 512; VV and VH; sigma-nought in dB). Splits: train 252, val 89, test 90, Bolivia 15 (a held-out flood event). The label -1 (no data) is remapped to 255 and ignored in the loader, the loss and the metric.

**Target: NISAR L2 GCOV, collection `NISAR_L2_GCOV_PROVISIONAL_V1`, path 68 / frame 90, descending** (ASF DAAC). Eight granules, 18 Jun to 22 Sep 2026, listed in `data/granule_manifest.csv`. All are PROVISIONAL products. The frame alternates polarisation modes: only 18 Jun, 12 Jul, 29 Aug and 22 Sep carry HV; the other four are HH only. GCOV is gamma-nought in linear power. Every experiment reported here uses the 18 Jun 2026 granule alone.

**Common preprocessing** (`docs/radiometry.md`). NISAR is converted from linear gamma-nought to dB, values below -40 dB are clamped up to -40 dB, and both domains then go through the same dB-to-[0, 1] scaling over the window [-50, 1] dB (decision 0.5).

**NISAR validity** (`docs/validity_mask.md`). A NISAR pixel is valid only where the GCOV `mask` layer equals 1 (0 = partially focused or invalid, 255 = outside the acquisition extent, other values = subswaths). Invalid pixels are excluded from every statistic and from scoring.

## 3. Models

Both arms are a U-Net decoder over a pretrained encoder, built by
`src/nisar_flood/models/builder.py` from the `model` block of a config:

| arm | encoder | timm / smp name | issue |
|---|---|---|---|
| CNN | ResNet50 | `resnet50` | #19 |
| transformer | MaxViT-base | `tu-maxvit_base_tf_512` | #20 |

Both take 2 input channels and emit 2 classes. ImageNet weights are 3-channel,
so segmentation_models_pytorch adapts the first convolution by summing the
pretrained kernels across the missing channel.

Each is trained on the Sen1Floods11 train split, the checkpoint is selected by
the headline metric on the validation split, and test and Bolivia are evaluated
once, after training. Published checkpoints and their results:

| arm | best epoch | test | Bolivia | report |
|---|---|---|---|---|
| ResNet50 | 43 | 0.4291 | 0.4633 | `reports/unet_resnet50_seed0/` |
| MaxViT-base | 46 | 0.4434 | 0.4503 | `reports/unet_maxvit_seed0/` |

Both checkpoints are published as `seed0/best.pt` in the project's Hugging Face
repositories, and RQ1, RQ2 and RQ3 all load those same weights, so the three
research questions are anchored to one set of parameters.

`builder.py` also carries two further encoder entries, `maxvit_base_in21k` and
`maxvit_base_in1k`, with configs `configs/unet_maxvit_in21k_60.yaml` and
`configs/unet_maxvit_in1k_60.yaml` (#83). They are the same MaxViT-base
architecture under explicit ImageNet-21k and ImageNet-1k pretraining tags, at 60
epochs, queued as a recall follow-up to #20. Nothing in this document, and no
number in `reports/`, comes from them: they are untrained and unreported as of
the freeze. If they are trained and reported later, that is an amendment.

## 4. Evaluation protocol

1. **Headline metric:** per-chip mean of water-class IoU, with each chip weighted equally. This is how the Sen1Floods11 paper (Bonafilia et al., CVPRW 2020) reports IoU. Implemented as `iou_water_per_chip_mean` in `metrics/iou.py`.
2. **Also reported:** pooled water IoU, not-water IoU, precision, recall and F1, plus the number of chips that could be scored. Pixels labelled 255 are never counted.
3. **Chips with no water** in either label or prediction cannot be scored for water IoU; they are skipped in the per-chip mean and the count is reported.
4. **Zero-shot:** the source checkpoint is applied to NISAR chips with no weight update, using the mapping in decision 0.2. Reported in `reports/zero_shot/`.

   **Deviation.** Results are *not* reported per regime. Suspected flooded
   forest is a separate label class (2) that is excluded from every metric: it
   cannot be confirmed from the radar alone and no reference layer verifies it.
   It is 16.7% of the labelled area, measured over the 55 label rasters.
   `by_regime` is null for every method in
   `reports/zero_shot/zero_shot_results.json`. A class-2 diagnostic is reported
   in its place (`reports/class2_diagnostic/`,
   `scripts/class2_diagnostic.py`): the share of flooded-forest pixels each
   model calls water, MaxViT 1.97% against ResNet50 0.30%, alongside the
   backscatter of each labelled class. Suspected flooded vegetation sits
   1.58 dB brighter than dry land in HH with overlapping interquartile ranges,
   so on this scene the class is not separable from dry land on radiometry
   alone. Those are shares of pixels, not accuracies, and the flags were drawn
   partly from this same imagery, so label and measurement are not independent.
   The open-water against flooded-forest comparison, a stated aim of the
   project, is unmeasured.

5. **Fine-tuning:** n = 0, 5, 10, 20, 35 labelled NISAR chips, three seeds per
   point, scored on the 20 held-out chips. Every point receives the same fixed
   budget of 300 optimiser steps rather than a fixed number of epochs, so the
   curve does not confound more data with more training.
   `configs/finetune.yaml`, `src/nisar_flood/experiments/finetune_curve.py`.
6. **Seeds.**

   **Deviation.** The draft asked for at least three training seeds per source
   model. One seed per arm was trained and published (seed 0), so differences
   between the two arms below roughly 0.02 are not interpretable. Three
   additional ResNet50 seeds were trained for RQ3 and show how much the
   polarisation effect varies between checkpoints; no MaxViT seeds beyond seed 0
   exist. The three seeds in RQ2 are fine-tuning seeds, not source-training
   seeds.
7. **Transfer gap:** headline IoU on the Sen1Floods11 test split minus zero-shot
   headline IoU on NISAR.

   **Deviation.** The gap is negative. Both arms score higher on NISAR
   (0.6675 and 0.7524, unpaired) than on their own test split (0.4291 and
   0.4434). The NISAR chips average 38% water against 12.5% in Sen1Floods11, so
   the most likely explanation is that the scene is easier, not that transfer is
   free. Because there is no positive gap, any quantity defined as a share of
   the gap is undefined, and `share_of_gap` is null wherever it appears. The two
   sets of chips differ in region, label provenance and radiometry, so the
   comparison is not like for like and should not be presented as NISAR being
   easy.
8. **RQ3 design.**

   **Deviation.** Wavelength and polarisation were not separated using dual-pol
   against HH-only granules. Instead polarisation alone is bounded within
   Sentinel-1, by feeding a trained VV/VH model its channels permuted —
   `identity` (VV, VH), `swap` (VH, VV), `co_only` (VV, VV), `cross_only`
   (VH, VH) — holding sensor, wavelength, region and radiometry fixed. The swap
   is harsher than the real VV-to-HH change, so it bounds sensitivity rather
   than estimating the effect. Wavelength is therefore not isolated at all.
   `src/nisar_flood/experiments/polarisation_ablation.py`,
   `docs/findings/rq3_polarisation_ablation.md`.
9. **Hypotheses and thresholds.**

   **Deviation.** No expected directions or thresholds were stated before
   results were seen. Every finding in this project is therefore exploratory,
   and the intervals reported are descriptive, not tests.
10. **Same preprocessing in both domains.** One shared function,
    `preprocess_sar_db` in `src/nisar_flood/datasets/transforms.py`, turns dB
    values into model input. There are no domain-specific scalings or
    normalisation statistics.
11. **NISAR scoring mask.** NISAR pixels whose validity mask is not 1 are set to the ignore value (255) in the labels, so they are excluded from IoU, precision, recall and F1, as no-data pixels are in Sen1Floods11. The 255 in the NISAR `mask` layer ("outside the acquisition extent") and the 255 in our labels ("ignore") are different arrays.
12. **Chip overlap and splitting.** NISAR chips are 512 x 512 at stride 400
    (`src/nisar_flood/pipeline/chipping.py`), so adjacent chips share 112 pixels.

    **Deviation.** The draft required assignment by spatial block with a gap of
    at least one chip between the sides. The RQ2 splits are instead stratified
    by water fraction and drawn at random within strata
    (`scripts/make_rq2_splits.py`), with no spatial constraint. Adjacent,
    overlapping chips can therefore fall on opposite sides of the train and test
    split. The RQ2 curve should be read as optimistic for that reason, and the
    bootstrap intervals throughout as too narrow, since the chips they resample
    are not independent.

## 5. Fallback ladder (low-water baseline)
If a usable low-water frame is not available, try these in order and stop at the first that works.
1. **NISAR dry-season granule.** Not used. The gauge series shows the river still falling on 22 Sep, the lowest-water candidate in the manifest.
2. **Prior-year ALOS-2 PALSAR-2 dry-season scene** (issue #36). Queued in `data/granule_manifest.csv` as `ALOS2565117100-241109` (9 Nov 2024) but never downloaded or processed.
3. **JERS-1 low-water wetland mask.** Held as a published reference layer (`src/nisar_flood/groundtruth/`), used for label support rather than as a low-water frame.
4. **Never-flooded uplands** within the granules already held. Used implicitly, through the HAND terrain component of the labels.

No rung was reached, because no result reported here needs one.
**Independence:** the headline result is scored against HAND/gauge-derived labels and the published reference, so it does not depend on the low-water frame.

## 6. Label uncertainty (limitations)
**Source labels (Sen1Floods11).**
- The hand labels were produced by analysts correcting Sentinel-2-derived water maps; areas they could not identify confidently are marked no data and ignored. Label error has not been quantified.
- Water is a minority class: 9.5% (train), 11.0% (val), 12.5% (test), 15.9% (Bolivia) of valid pixels.
- None of the 446 chips overlap the Central Amazon study area, so any NISAR gap mixes sensor effects with a change of region and land cover. Flooded-forest coverage in Sen1Floods11 has not been measured.
- Only the train split was checked for chips with no labelled pixels (1 of 252).

**Target labels (NISAR).** 55 chips, hand-labelled by the four team members
against a shared protocol (`docs/labelling_protocol.md`). Classes: 1 water,
0 dry, 2 suspected flooded vegetation (flagged, never scored), -1 unusable.
Measured composition over the 55 rasters: 52.3% dry, 31.0% water, 16.7%
suspected flooded vegetation.
- Agreement between labellers was measured on five calibration chips: mean pairwise water IoU 0.827 over 30 pairs, ranging 0.695 to 0.970 by chip (`docs/evidence/calibration_agreement.md`). No model score should be read as meaningful above that ceiling.
- Stage + HAND gives a modelled inundation estimate, not an observation. At least one chip (`005600_014000`) carries large labelled water with no corresponding dark return in HH.
- JERS-1 masks are historical and coarse.
- Temporal-change labels are silver labels and carry extra noise.
- Sentinel-1 flood maps are a comparison baseline only, never ground truth.

**Sensor and processing differences.**
- Sen1Floods11 is sigma-nought; NISAR GCOV is gamma-nought. The two differ by roughly cos(incidence angle), a few dB that varies with angle (`docs/radiometry.md`). This is accepted, not corrected, and adds to the transfer gap alongside wavelength and polarisation, so RQ3 cannot attribute the whole gap to those two.
- NISAR granules are PROVISIONAL products. Values may change on reprocessing, so granule IDs and the processing version are recorded.

## 7. Amendments log
| Date | Section | Change | Reason |
|---|---|---|---|
| 2026-12-06 | 0 | All five open decisions resolved and recorded against the code that implements them. | The experiments are complete; the file described a plan that had already been overtaken. |
| 2026-12-06 | 1, 4.5 | Fine-tuning sizes corrected from 0/10/25/all to 0/5/10/20/35. | Only 55 chips were labelled, of which 35 form the adaptation pool and 20 the test split. |
| 2026-12-06 | 3 | Models section filled in with both arms and their published results. | Depended on decision 0.1. |
| 2026-12-06 | 4.4 | Per-regime reporting recorded as not done. | Flooded forest cannot be confirmed from radar alone and has no verifying reference layer, so class 2 is excluded from scoring. |
| 2026-12-06 | 4.6 | Source-training seeds recorded as one per arm, not three. | Compute. The three RQ2 seeds are fine-tuning seeds; three extra ResNet50 seeds exist only for RQ3. |
| 2026-12-06 | 4.7 | Transfer gap recorded as negative, and share-of-gap quantities as undefined. | Both arms score higher on NISAR than on the Sentinel-1 test split; the NISAR scene is far wetter. |
| 2026-12-06 | 4.8 | RQ3 recorded as a within-Sentinel-1 channel permutation. | Separating wavelength would need the HH-only granules, and the fill for the missing channel was never decided. |
| 2026-12-06 | 4.9 | Hypotheses recorded as not pre-stated. | None were written down before results were seen. |
| 2026-12-06 | 4.12 | Spatial-block splitting recorded as not implemented. | The RQ2 splits are stratified by water fraction without a spatial constraint, so overlapping chips can straddle the split. |
| 2026-12-06 | 5 | Fallback ladder marked unused, with the status of each rung. | No reported result depends on a low-water frame. |
| 2026-12-07 | 4.4 | Class-2 diagnostic recomputed, committed to `reports/class2_diagnostic/` and extended with backscatter by labelled class. MaxViT's share corrected from 1.8% to 1.97%. | The quoted figures were not reproducible from any committed file; recomputing them showed the MaxViT figure was wrong. |
| 2026-12-08 | 3 | Recorded the two in21k/in1k MaxViT encoder entries and their 60-epoch configs as queued, untrained and unreported. | #83 merged them after the freeze; a reader finding the configs would otherwise not know whether any reported number came from them. |
