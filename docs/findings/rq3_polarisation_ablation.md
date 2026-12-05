# Finding: how much of the transfer gap can polarisation explain? (RQ3, #23)

**Status: complete.** Two runs are reported. The three-seed run below measures how
much the swap drop varies between checkpoints. A second run, added afterwards, uses
the same Hugging Face `seed0/best.pt` checkpoints as RQ1 (#22) and RQ2 (#24), so all
three research questions are anchored to the same weights; its raw output is
committed at `reports/polarisation_ablation/hf_resnet50/` and `hf_maxvit/`.

**Result in one line:** feeding the VV/VH model its channels swapped cuts test water
IoU from 0.406 to 0.255, a drop of 0.147 (36%), so the model is clearly sensitive to
polarisation identity. Because the swap is much harsher than the real VV to HH change
and RQ1 found no positive transfer gap, this does not attribute any share of a NISAR
loss to polarisation.

## Question

Sen1Floods11 is C-band VV/VH. NISAR land mode is L-band HH/HV. A drop in IoU on
NISAR could be wavelength or polarisation, and the two cannot be separated after
the fact. Can we bound the polarisation part using Sentinel-1 alone?

## Method

Train the source model on VV/VH as usual (no change to training). At test time,
feed Sentinel-1 test and Bolivia chips with the two channels permuted and measure
how much water IoU is lost. Sensor, wavelength, region and radiometry are all
fixed, so any loss comes from the channel change.

| arm | channels fed to the model | purpose |
|---|---|---|
| identity | (VV, VH) | reference, as trained |
| swap | (VH, VV) | the ablation in the ticket |
| co_only | (VV, VV) | diagnostic: how much the model needs VH |
| cross_only | (VH, VH) | diagnostic: how much the model needs VV |

Metric: per-chip mean water IoU (`iou_water_per_chip_mean`), the same headline
metric as the rest of the project. The drop is computed per chip and paired
across arms, with a 95% bootstrap interval over chips. With several seeds, the
mean and range of the drop across seeds are reported.

Code: `src/nisar_flood/experiments/polarisation_ablation.py`
Tests: `tests/test_polarisation_ablation.py`

## How to read it

The swap puts cross-pol where the model learned to expect co-pol. The real
change from VV to HH is milder, because both are co-pol. So the swap is a stress
test, not an estimate of the true polarisation effect.

- **Small drop:** strong evidence. Even a severe polarisation change costs
  little, so polarisation cannot explain much of the gap.
- **Large drop:** only an upper-bound-style signal. The model is sensitive to
  polarisation identity, but that does not show polarisation caused the gap.
  Report the share of the gap as "at most about this much".
- **Share above 100%:** the swap cost more than the whole gap, so it is harsher
  than the real change and the share is not meaningful.

## What this does not separate

The ablation isolates polarisation. The rest of the gap is a mixture of
wavelength, region and land cover (no Sen1Floods11 chip overlaps the Central
Amazon), and the sigma-nought vs gamma-nought difference (`docs/radiometry.md`).
Without this experiment, the remainder cannot be attributed to wavelength alone.

Open decision 0.2 in `docs/methods.md` (how HH/HV is mapped onto the VV/VH
input) changes what the swap stands for. If HH goes to the VV slot and HV to the
VH slot, the NISAR input is *not* a swap, and this result bounds polarisation
sensitivity but is not a replica of the zero-shot condition.

## Input from RQ1 (#22)

Zero-shot NISAR per-chip mean water IoU, from `reports/zero_shot/zero_shot_results.json`
on branch `22-rq1-zero-shot-eval` (commit `9bc07de`): **ResNet50 0.6675** (53 chips
scored), MaxViT-base 0.7524. One granule, `N023_20260618`, 55 chips. RQ1 maps HH to
the VV slot and HV to the VH slot, so the NISAR input is *not* a channel swap.

**There is no positive transfer gap on this metric.** The ResNet50 baseline scored
0.4291 on the Sentinel-1 test split (`reports/unet_resnet50_seed0/eval.json`), below
its 0.6675 on NISAR. A share of the gap is undefined when the gap is not positive, so
the result is reported as the swap drop itself, and the share is left blank. The NISAR
set is 55 chips from one scene with excluded pixels and different label provenance, so
the two scores are not like for like, and the comparison should not be read as NISAR
being easier for the model.

## Results

Source models: three U-Net ResNet50 checkpoints (seeds 0, 1, 2; best epochs 71, 33,
65). Metric `iou_water_per_chip_mean`. Test split (90 chips). "Drop" is the mean
across the three seeds of the per-chip paired drop versus identity; the bracket is
the range across seeds, not a confidence interval. The per-seed 95% chip-bootstrap
intervals are in `results.json` on Drive.

| arm | IoU (mean of 3 seeds) | drop vs identity [min, max across seeds] |
|---|---|---|
| identity (VV, VH) | 0.4063 | |
| swap (VH, VV) | 0.2554 | +0.1470 [+0.0681, +0.2262] |
| co_only (VV, VV) | 0.2354 | +0.1673 [+0.1003, +0.2294] |
| cross_only (VH, VH) | 0.1296 | +0.2743 [+0.2732, +0.2756] |

Bolivia (15 chips, out-of-distribution), same layout:

| arm | IoU | drop vs identity [min, max across seeds] |
|---|---|---|
| identity | 0.4142 | |
| swap | 0.3633 | +0.0509 [-0.0202, +0.1788] |
| co_only | 0.3984 | +0.0158 [-0.0399, +0.0970] |
| cross_only | 0.1827 | +0.2315 [+0.2067, +0.2476] |

Gap to NISAR zero-shot (RQ1, ResNet50 0.6675): not positive (Sentinel-1 test IoU is
below it), so the share of the gap is undefined (`share_of_gap_swap` is null).

## What it shows

- **The model uses polarisation identity.** Swapping VV and VH loses about a third of
  test IoU (0.406 to 0.255). Putting VH in both slots is worse (0.130), and putting VV
  in both slots also costs 0.167, so the model relies on both channels, not VV alone.
- **The swap effect varies a lot between seeds** (drop 0.07 to 0.23), while the
  cross_only drop is nearly identical across seeds (0.273 to 0.276). Three seeds is
  enough to say the drop is real on test, but not to pin down its size.
- **Bolivia is inconclusive.** The swap drop there is 0.05 and its range crosses zero
  (-0.02 to +0.18), on only 15 chips. The co_only drop is also small (0.016). Only
  cross_only is clearly harmful.
- **What it does not show.** The swap puts cross-pol where co-pol was expected, a far
  larger change than VV to HH. RQ1 mapped HH to the VV slot and HV to the VH slot and
  found no loss (0.6675 on NISAR), which is the benign direction, not a swap. So the
  large swap drop is an upper-bound-style sensitivity signal and cannot be read as the
  share of any NISAR transfer loss. There is no such loss to share on this metric.
- **Checkpoint caveat.** These seeds are the team's trained checkpoints (identity
  0.4063), not the Hugging Face seed-0 checkpoint RQ1 used (epoch 43). The two are close
  but not identical weights.

## The linked run: the checkpoints RQ1 and RQ2 use

The three-seed run above uses checkpoints retrained for this experiment. RQ1 and RQ2
both use `seed0/best.pt` from the Hugging Face repositories, so the ablation was run
again on those exact weights. Both arms reproduce their published Sentinel-1 scores
to four decimals — ResNet50 0.4291 and 0.4633, MaxViT 0.4434 and 0.4503, matching
`reports/unet_resnet50_seed0/eval.json` and `reports/unet_maxvit_seed0/eval.json` —
which confirms the whole chain is on one set of weights.

Test split, 87 chips paired, 95% chip-bootstrap intervals:

| arm | ResNet50 | drop | MaxViT | drop |
|---|---|---|---|---|
| identity (VV, VH) | 0.4291 | | 0.4434 | |
| swap (VH, VV) | 0.1270 | +0.2992 [+0.245, +0.352] | 0.1795 | +0.2554 [+0.203, +0.306] |
| co_only (VV, VV) | 0.1521 | +0.2734 [+0.224, +0.323] | **0.3220** | **+0.1101 [+0.075, +0.146]** |
| cross_only (VH, VH) | 0.1255 | +0.3007 [+0.247, +0.354] | 0.1785 | +0.2565 [+0.205, +0.307] |

Bolivia, 15 chips:

| arm | ResNet50 | drop | MaxViT | drop |
|---|---|---|---|---|
| identity | 0.4633 | | 0.4503 | |
| swap | 0.1755 | +0.2877 [+0.168, +0.415] | 0.1802 | +0.2701 [+0.154, +0.389] |
| co_only | 0.2510 | +0.2123 [+0.113, +0.322] | 0.2868 | +0.1636 [+0.081, +0.257] |
| cross_only | 0.1724 | +0.2909 [+0.171, +0.419] | 0.2055 | +0.2448 [+0.129, +0.369] |

### What the linked run adds

- **The Hugging Face checkpoint is about twice as polarisation-dependent as the three
  retrained ones.** Its swap drop is 0.2992 against their 0.1470. It also scores
  higher (0.4291 against 0.4063), so the better checkpoint is the more brittle one.
  Any single-checkpoint statement about polarisation sensitivity should be read with
  that in mind.

- **MaxViT survives on co-pol alone; ResNet50 does not.** Fed VV in both slots,
  MaxViT keeps 0.3220 of 0.4434, a loss of 25%. ResNet50 falls to 0.1521 of 0.4291,
  a loss of 64%. Under the swap the two are alike, so the difference is specifically
  about needing the cross-polarised channel, not about polarisation order.

- **That is a candidate mechanism for RQ1.** NISAR land mode is HH/HV and only four
  of the eight granules carry HV (`docs/methods.md`). A model that degrades by a
  quarter rather than two thirds when the cross-pol channel is uninformative is the
  one that should transfer better, and MaxViT is indeed 0.076 ahead of ResNet50
  zero-shot on NISAR (0.7086 against 0.6326 on the 20 RQ2 test chips). This is a
  consistent explanation, not a demonstration: both are single checkpoints, and the
  ablation is on Sentinel-1 while the transfer result is on NISAR.

- **The share of the gap is undefined for both arms**, as before: identity 0.4291 and
  0.4434 are below the NISAR zero-shot scores of 0.6675 and 0.7524.

### Reproduce the linked run

```bash
nisar-flood polarisation-ablation --checkpoint runs/unet_resnet50/seed0/best.pt \
    --root data/sen1floods11 --nisar-iou 0.6675 \
    --out reports/polarisation_ablation/hf_resnet50

nisar-flood polarisation-ablation --checkpoint runs/unet_maxvit/seed0/best.pt \
    --root data/sen1floods11 --nisar-iou 0.7524 \
    --out reports/polarisation_ablation/hf_maxvit
```

Both checkpoints come from the Hub:
`hf download nisar-flood-mapping/unet-resnet50-sen1floods11 seed0/best.pt` and the
MaxViT equivalent.

## Where this sits

- **RQ1, zero-shot (#22)** — `reports/zero_shot/`. Supplies the NISAR scores above
  and the finding that there is no transfer gap.
- **RQ2, the fine-tuning curve (#24)** — `reports/rq2_finetune_resnet50/` and
  `reports/rq2_finetune_maxvit/`. Its n=0 points are the same zero-shot numbers on
  the 20 held-out chips.

## Reproduce

```bash
nisar-flood polarisation-ablation \
    --checkpoint runs/unet_resnet50/seed0/best.pt \
                 runs/unet_resnet50/seed1/best.pt \
                 runs/unet_resnet50/seed2/best.pt \
    --nisar-iou 0.6675
```

Writes `reports/polarisation_ablation/results.json` and `per_chip.csv`.
