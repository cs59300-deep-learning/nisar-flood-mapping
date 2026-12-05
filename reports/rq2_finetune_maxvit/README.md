# RQ2 fine-tuning curve, U-Net + MaxViT-base (issue #24)

The transformer arm of the fine-tuning curve, run exactly as the CNN arm in
`reports/rq2_finetune_resnet50`: the Sen1Floods11 source checkpoint from #20 is
adapted to n chips from the 35-chip pool in `data/labels/rq2_splits.json` and
scored on the same 20 held-out test chips.

Thirteen runs, 85 GPU-minutes on a T4, against 18 for the CNN arm.

| file | contents |
|---|---|
| `curve.json` | per-n mean and standard deviation over seeds, and the full config |
| `curve.png` | the curve with error bars |
| `run_n{n}_seed{s}.json` | one run: metrics, the chips it trained on, per-chip IoU |

Reproduced by `notebooks/08_rq2_finetune_maxvit.ipynb`, committed with its outputs.

## Results

Water IoU, per-chip mean over the 20 test chips. 300 optimiser steps at learning
rate 5e-5, batch 4 with two accumulation steps, averaged over seeds 0, 1 and 2.

| chips | MaxViT | std | gain over n=0 | precision | recall | ResNet50 | MaxViT advantage |
|---|---|---|---|---|---|---|---|
| 0 | 0.7086 | — | — | 0.905 | 0.879 | 0.6326 | +0.0759 |
| 5 | 0.7120 | 0.0089 | +0.0034 | 0.877 | 0.894 | 0.7117 | +0.0003 |
| 10 | 0.7154 | 0.0066 | +0.0069 | 0.901 | 0.883 | 0.7086 | +0.0068 |
| 20 | 0.7389 | 0.0026 | +0.0303 | 0.922 | 0.889 | 0.7169 | +0.0220 |
| 35 | 0.7457 | 0.0010 | +0.0372 | 0.924 | 0.892 | 0.7285 | +0.0173 |

## What the two arms say

**Without any NISAR data the transformer is far ahead**: 0.7086 against 0.6326.
Whatever the CNN loses crossing from C-band to L-band, the transformer largely
does not.

**Five chips erase that advantage entirely.** At n=5 the arms are level — 0.7120
against 0.7117, a difference of 0.0003 against seed spreads near 0.008. The CNN
recovers in five chips what the transformer never lost.

**Past twenty chips the transformer pulls ahead again**, ending 0.017 higher.

**The curves have opposite shapes.** The CNN takes 83% of its total gain by n=5 and
then plateaus. The transformer barely moves until n=10, then climbs steeply
between 10 and 20.

**They fail differently when unadapted.** The CNN's zero-shot precision is 0.957
against recall 0.806: it marks only what it is sure of and misses a fifth of the
flood. The transformer starts balanced at 0.905 and 0.879. Fine-tuning moves the
CNN a long way — recall to 0.902 at n=5 — while the transformer barely shifts,
because it has little to correct.

**The transformer is markedly more stable once adapted.** Standard deviation over
seeds falls to 0.0026 at n=20 and 0.0010 at n=35, against 0.0113 and 0.0059 for the
CNN.

**It costs about five times the compute per run**, 5.5 to 8 minutes against 1.2 to 1.6.

A practitioner reading this gets a usable rule: with no labels, pay for the
transformer; with five labels, the cheap CNN is its equal; past twenty, the
transformer is worth its cost again.

## How to read these numbers

- **n=0 is the curve's anchor, not the RQ1 result.** The reportable zero-shot
  figure, split by open water and flooded vegetation and compared against a dB
  threshold, comes from #22.
- **At n=35 the pool is exhausted**, so all three seeds train on the same chips and
  the spread reflects training randomness alone.
- **No checkpoint selection**, and **a fixed step budget rather than epochs**, as in
  the CNN arm.
- **Batch 4 with two accumulation steps in both arms**, so the Dice term is pooled
  over the same number of chips in each. See the CNN arm's README for the
  measurement behind that choice.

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
    --config configs/finetune.yaml --name rq2_finetune_maxvit \
    --source-config configs/unet_maxvit.yaml \
    --source-checkpoint runs/unet_maxvit/seed0/best.pt \
    --batch-size 4 --accum-steps 2 --workers 2 \
    --out runs/rq2_finetune_maxvit
```

The run files are also on the Hub at
`nisar-flood-mapping/unet-maxvit-sen1floods11`, under `rq2_finetune/maxvit/`.
