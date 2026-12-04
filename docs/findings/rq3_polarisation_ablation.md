# Finding: how much of the transfer gap can polarisation explain? (RQ3, #23)

**Status: ablation run complete (3 seeds, Sentinel-1 only).** Per-seed
`results.json` and `per_chip.csv` are on the team Drive
(`MyDrive/nisar_flood/reports/polarisation_ablation/`); the cross-seed summary is
committed at `reports/polarisation_ablation/summary.json`.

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

## Reproduce

```bash
nisar-flood polarisation-ablation \
    --checkpoint runs/unet_resnet50/seed0/best.pt \
                 runs/unet_resnet50/seed1/best.pt \
                 runs/unet_resnet50/seed2/best.pt \
    --nisar-iou 0.6675
```

Writes `reports/polarisation_ablation/results.json` and `per_chip.csv`.
