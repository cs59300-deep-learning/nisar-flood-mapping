# RQ2 fine-tuning curve, U-Net + ResNet50 (issue #24)

How much of the Sentinel-1 to NISAR transfer loss is recovered by fine-tuning on a
small number of hand-labelled NISAR chips. The CNN source model
(`reports/unet_resnet50_seed0`) is adapted to n chips drawn from the 35-chip pool
in `data/labels/rq2_splits.json` and scored on the 20 held-out test chips.

Thirteen runs, 18 GPU-minutes in total on a T4.

| file | contents |
|---|---|
| `curve.json` | per-n mean and standard deviation over seeds, and the full config |
| `curve.png` | the curve with error bars |
| `run_n{n}_seed{s}.json` | one run: metrics, the chips it trained on, per-chip IoU |

Reproduced end to end by `notebooks/07_rq2_finetune_resnet50.ipynb`, which is
committed with its outputs.

## Results

Water IoU, per-chip mean over the 20 test chips. Each point is 300 optimiser steps
at learning rate 5e-5, batch 4 with two accumulation steps, averaged over seeds 0,
1 and 2.

| chips | per-chip mean | std over seeds | gain over n=0 | share of the gain at n=35 | precision | recall |
|---|---|---|---|---|---|---|
| 0 | 0.6326 | — | — | — | 0.957 | 0.806 |
| 5 | 0.7117 | 0.0077 | +0.0791 | 83% | 0.882 | 0.902 |
| 10 | 0.7086 | 0.0015 | +0.0760 | 79% | 0.915 | 0.880 |
| 20 | 0.7169 | 0.0113 | +0.0843 | 88% | 0.918 | 0.882 |
| 35 | 0.7285 | 0.0059 | +0.0958 | 100% | 0.932 | 0.879 |

**Five chips recover 83% of what thirty-five recover.** Almost the whole
effect arrives with the first handful of chips. Beyond that the curve is nearly
flat: n=10 scores marginally *below* n=5, and the two are indistinguishable given
the spread, so the honest reading is a jump at 5, a plateau, then a slow climb at
20 and 35.

**Fine-tuning changes the model's willingness to call water, not its idea of what
water looks like.** Un-adapted, it is extremely conservative: precision 0.957,
recall 0.806 — nearly everything it marks is water, but it misses a fifth of the
flood. Five chips move recall to 0.902 and drop precision to 0.882. The remaining
points claw precision back without losing recall.

## How to read these numbers

- **n=0 is the curve's anchor, not the RQ1 result.** It is the un-adapted source
  model scored on the 20 test chips. The reportable zero-shot figure, broken down
  by open water and flooded vegetation and compared against a dB threshold, comes
  from #22.
- **At n=35 the pool is exhausted**, so all three seeds train on the same 35 chips.
  The spread there reflects training randomness alone, not the draw, and its error
  bar is not comparable to the ones at n=5 and n=10.
- **No checkpoint selection.** The pool and the test set are the only labelled NISAR
  data available, so there is no third split on which to choose an epoch. Every run
  is scored as it stands after the full step budget.
- **A fixed step budget, not epochs**, so moving along the curve changes how many
  distinct chips the model has seen and nothing else.
- **Batch 4 with two accumulation steps, in both arms.** The Dice term pools over
  one forward pass, so a true batch 8 in one arm and an accumulated batch in the
  other would be two different losses. Measured on these chips, the gradients of the
  two formulations agree to a cosine similarity of 0.986 on average and 0.80 at
  worst. Matching the arms removes the question. An earlier version of this run used
  batch 8 without accumulation and scored about 0.02 lower at small n; it is
  superseded.
- **"N chips recover X% of the gap"** is not stated here. The gap is the source
  model's Sentinel-1 score minus its zero-shot NISAR score, and the second term is
  #22's to report.

## Where this sits

This is one of three measurements on the same 55 hand-labelled chips, the same
checkpoints and the same metric, so the numbers can be read together:

- **RQ1, zero-shot (#22)** — `reports/zero_shot/`. Both source models on NISAR with
  no adaptation, against an Otsu threshold and a label-tuned dB threshold. Its
  per-chip scores restricted to the 20 test chips reproduce this curve's n=0 point
  exactly: 0.6326 for ResNet50 and 0.7085 for MaxViT.
- **RQ3, polarisation (#23)** — `reports/polarisation_ablation/`. How much of the
  channel information the source model actually uses, measured on Sentinel-1 alone
  by permuting VV and VH.

The three share one finding that was not expected: **there is no transfer gap.**
Every zero-shot NISAR score is well above the same checkpoint's Sen1Floods11 test
score, so "recover X% of the gap" has no denominator. The quantity this curve
reports instead is the gain over the unadapted model on the same chips.

## Reproducing

```bash
PYTHONPATH=src python -m nisar_flood.experiments.finetune_curve \
    --config configs/finetune.yaml --batch-size 4 --accum-steps 2 --workers 2 \
    --out runs/rq2_finetune_resnet50
```

The split is read from `data/labels/rq2_splits.json` and is not re-drawn;
`docs/rq2_splits.md` explains how it was built.
