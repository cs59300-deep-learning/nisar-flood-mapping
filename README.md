# NISAR Flood Mapping: Sentinel-1 to NISAR Deep Learning Transfer

## Overview

**NISAR Flood Mapping** investigates whether deep-learning flood segmentation
models trained on **Sentinel-1 SAR imagery** can transfer effectively to
the new **NISAR L-band SAR imagery**.

The project measures the difference in performance between the two
satellite domains, and how much labelled NISAR data is required to adapt a
source model. Results are summarised under [Results](#results) and written up
in `reports/results_section.md`.

## Problem

Floods often occur during storms and at night, when optical satellite
imagery can be limited by clouds and lack of illumination. SAR provides
day-and-night, cloud-penetrating observations.

However, existing flood models are largely developed using Sentinel-1
C-band data. NISAR uses L-band radar, which interacts differently with
vegetation and can reveal flooded forests that shorter-wavelength radar
may miss.

The key question is:

> **Can a flood model trained on Sentinel-1 transfer to NISAR, and how
> much adaptation is needed?**

## Research Questions

1.  **Zero-shot transfer:** How much does a Sentinel-1-trained model's
    performance drop when applied directly to NISAR?
2.  **Adaptation:** How many labeled NISAR samples are needed to recover
    performance?
3.  **Cause of the gap:** How much of the performance difference can be
    explained by wavelength and polarization differences?

## Approach

The project follows three main phases:

### 1. Pretraining

Train two source models on the **Sen1Floods11** Sentinel-1 dataset, sharing
one training loop and differing only in the encoder:

-   **U-Net + ResNet50** — the CNN arm (#19)
-   **U-Net + MaxViT-base** — the transformer arm (#20)

Transformer encoders lead this benchmark (DeepSARFlood, 2025), so both arms are
carried through every experiment rather than one being treated as a baseline.
Configurations are in `configs/unet_resnet50.yaml` and `configs/unet_maxvit.yaml`.

### 2. Zero-Shot Evaluation

Apply the trained model directly to real NISAR imagery without
fine-tuning and measure its IoU performance.

### 3. Fine-Tuning

Fine-tune both arms on 0, 5, 10, 20 and 35 labelled NISAR chips, three seeds
per point, against a held-out 20-chip test split. Every point gets the same
fixed budget of optimiser steps, so the curve separates "more data" from "more
training". The subsets are nested and stratified by water fraction
(`docs/rq2_splits.md`).

## Study Focus

Scoring covers **open water** only. Suspected flooded forest is labelled as a
separate class and excluded from every metric: it cannot be confirmed from the
radar alone, and no independent reference layer verifies it. It accounts for
16.7% of the labelled area, so the separate open-water and flooded-forest
comparison set out in the proposal is reported as a limitation rather than a
result. What the models do with that class, and how little it separates from
dry land on radiometry alone, is in `reports/class2_diagnostic/`.

The project also examines polarization differences between Sentinel-1
and NISAR as part of the analysis.

## Data

-   **Sentinel-1:** Sen1Floods11 benchmark dataset
-   **NISAR:** Real NISAR L-band imagery from the Central Amazon
    floodplain
-   **Study region:** Solimões--Negro confluence / Central Amazon
    floodplain

The NISAR data pipeline is in `src/nisar_flood/pipeline/` — data download,
HDF5 reading, dual-polarization processing, validity masking and chipping.
Experiments use GCOV scene 023_068_D_090, 18 Jun 2026; the eight candidate
granules are listed in `data/granule_manifest.csv`, of which four carry HV.

## Ground Truth

Because optical imagery cannot reliably observe flooding beneath forest
canopies, the project uses independent sources for validation:

1.  **Hydrology:** River-stage data combined with canopy-corrected
    terrain (HAND)
2.  **Expert wetland maps:** JERS-1 Amazon inundation masks
3.  **Temporal change:** Used as a supplementary/silver-label source

Sentinel-1 flood maps are used as a comparison baseline rather than as
final ground truth.

## Evaluation

The primary metric is **water Intersection over Union**, averaged over chips
(`iou_water_per_chip_mean`), which is how Sen1Floods11 reports it. The split by
flood regime set out in the proposal was not scored, for the reason given under
[Study Focus](#study-focus).

## Results

All figures are water IoU, per-chip mean. The full write-up is in
`reports/results_section.md`; `docs/project_status.md` tracks what is finished.

**Source models on Sen1Floods11** (`reports/unet_*_seed0/`), one seed each:

| model | test | Bolivia |
|---|---|---|
| U-Net + ResNet50 | 0.4291 | 0.4633 |
| U-Net + MaxViT-base | 0.4434 | 0.4503 |

**RQ1, zero-shot on 55 NISAR chips** (`reports/zero_shot/`), paired over the 53
chips every method scores:

| method | IoU |
|---|---|
| U-Net + ResNet50 | 0.6675 |
| Otsu threshold on HH | 0.7281 |
| U-Net + MaxViT | 0.7666 |
| dB threshold tuned on these labels | 0.7668 |

**There is no positive transfer gap.** Both models score higher on NISAR than on
their own Sentinel-1 test split. The NISAR chips are about 38% water against
12.5% in Sen1Floods11, so the scene is likely easier; the two numbers are not
comparable, and this should not be read as NISAR being easy. A plain threshold
matches the best model, so a deep model is not required for open water here.

**RQ2, fine-tuning curve on 20 held-out chips**
(`reports/rq2_finetune_resnet50/`, `reports/rq2_finetune_maxvit/`):

| NISAR chips | ResNet50 | MaxViT |
|---|---|---|
| 0 | 0.6326 | 0.7086 |
| 5 | 0.7117 | 0.7120 |
| 10 | 0.7086 | 0.7154 |
| 20 | 0.7169 | 0.7389 |
| 35 | 0.7285 | 0.7457 |

Five chips recover 83% of the CNN's total gain. The transformer leads with no
NISAR data at all, the arms meet at five chips, and the transformer pulls ahead
again from twenty, at roughly five times the compute.

**RQ3, polarisation** (`docs/findings/rq3_polarisation_ablation.md`): feeding a
VV/VH model its channels swapped costs 0.2992 of test IoU, so the models do
depend on polarisation identity. Fed co-pol in both slots, MaxViT keeps 73% of
its IoU where ResNet50 keeps 35% — a candidate mechanism for the transformer's
zero-shot lead, since NISAR is HH/HV and only four of the eight granules carry
HV. The swap is harsher than the real VV-to-HH change, and with no positive gap
to divide, no share of a NISAR loss is attributed to polarisation.

**Reference points.** A terrain-only rule using river stage and HAND, with no
radar at all, reaches 0.4318 on the same chips (0.5516 at its best possible
threshold). Agreement between the four human labellers averaged 0.827, which is
the ceiling any model is measured against.

## Expected Deliverables

-   A benchmark of Sentinel-1 → NISAR flood-model transfer
-   A labeled NISAR flood dataset for future research
-   Complete training and evaluation code (data download, HDF5 reading,
    dual-polarization processing, training, and evaluation)
-   An interactive flood-mapping demo
-   Research report and presentation

## Group Members

1.  **Varun Teja Chundru**
2.  **Nidhi Musale**
3.  **Yashada Ajit Tembe**
4.  **Pushan Verma**

## Course

**CS 59300 --- Application of Deep Learning**\
Research-Based Course Project\
**Instructor:** Dr. Zesheng Chen\
**September 2026**

## Project Goal

> **Measure how well existing flood AI transfers to NISAR, identify
> where it fails, and determine how much NISAR data is needed to make it
> work.**

## Demo app

An interactive flood-mapping tool (no code needed). From the repo root:

```bash
pip install -r requirements.txt
streamlit run src/nisar_flood/app/streamlit_app.py     # or: nisar-flood app
```

Open http://localhost:8501. Pages: **Flood Map** (date, chip and model, overlay on a
basemap), **Compare + Export** (backscatter / prediction / hand label, GeoTIFF and
summary downloads), **Transfer Results**, **Ground Truth**, **About**. It runs on CPU. A
checkpoint is used if `runs/**/best.pt` exists or `NISAR_FLOOD_CKPT` points at one;
otherwise the dB-threshold baseline is available.
