# RQ1: zero-shot on NISAR (issue #22)

Both Sen1Floods11 source models applied to the 55 hand-labelled NISAR chips with
no adaptation, against two threshold baselines. Produced by
`notebooks/05_zero_shot_nisar.ipynb`.

| file | contents |
|---|---|
| `zero_shot_results.json` | raw output: per-method metrics, per granule, checkpoints, settings |
| `per_chip.csv` | water IoU of every chip under every method |
| `paired_comparison.json` | the same results restricted to chips every method could score |
| `failures_resnet50.png`, `failures_maxvit.png` | the lowest-scoring chips for each model |

## Results

Water IoU, per-chip mean. The **paired** column is the one to quote: the raw
headline averages each method over the chips it happened to be able to score
(53, 54, 55 and 55), so those means are over different chip sets and are not
comparable with each other.

| method | unpaired | paired, 53 common chips | 95% interval | on the 20 RQ2 test chips |
|---|---|---|---|---|
| U-Net + ResNet50 | 0.6675 | 0.6675 | 0.582 – 0.748 | 0.6326 |
| Otsu threshold on HH | 0.7016 | 0.7281 | 0.645 – 0.802 | 0.6605 |
| U-Net + MaxViT | 0.7524 | 0.7666 | 0.694 – 0.829 | 0.7085 |
| Tuned dB threshold (−12 dB) | 0.7389 | 0.7668 | 0.699 – 0.827 | 0.7195 |

Paired differences on the common chips, with 95% bootstrap intervals:

| comparison | difference | interval | excludes zero |
|---|---|---|---|
| MaxViT − ResNet50 | +0.0991 | +0.056 to +0.147 | yes |
| MaxViT − Otsu | +0.0385 | +0.002 to +0.085 | yes |
| **ResNet50 − Otsu** | **−0.0606** | −0.105 to −0.019 | **yes** |
| Tuned threshold − ResNet50 | +0.0993 | +0.062 to +0.143 | yes |
| **Tuned threshold − MaxViT** | **+0.0001** | −0.012 to +0.013 | **no** |

## What this says

**There is no transfer gap.** Both models score far higher on NISAR than on their
own Sen1Floods11 test split (0.4291 and 0.4434). The expected C-band to L-band
degradation does not appear. These chips are wide Amazon channels averaging 38%
water, against 12.5% in Sen1Floods11, so the most likely explanation is that the
target scene is easier, not that L-band transfer is free.

**The CNN is beaten by a plain Otsu threshold**, by 0.061 with an interval that
excludes zero. No training, no model, one number per chip.

**The tuned threshold ties MaxViT exactly** — a difference of 0.0001 with an
interval spanning zero. Note this threshold was chosen on these labels, so it is
an optimistic bound rather than a fair competitor; it is labelled `oracle`
throughout. Even so, the best zero-shot deep model is statistically
indistinguishable from one tuned dB cutoff.

**Deep learning earns its place only after adaptation.** Fine-tuning on the same
chips reaches 0.7285 and 0.7457 (see #24), above the tuned threshold's 0.7195 on
the same 20 chips.

## Limits

- **No open-water versus flooded-vegetation split.** The chips carry no regime
  layer, so `by_regime` is null for every method. The class-2 diagnostic in the
  notebook — what fraction of flagged vegetation each model calls water — is the
  available substitute, and it is a description of behaviour, not a score, because
  those pixels have no trusted label.
- **One scene, one date.** Everything here is the 18 June 2026 granule.
- **Single-seed checkpoints**, both from `seed0/best.pt` on the Hub.

## Where this sits

Three measurements share these chips, these checkpoints and this metric:

- **RQ2, the fine-tuning curve (#24)** — `reports/rq2_finetune_resnet50/` and
  `reports/rq2_finetune_maxvit/`. Its n=0 points reproduce the numbers in the last
  column of the table above exactly: 0.6326 and 0.7085.
- **RQ3, polarisation (#23)** — `reports/polarisation_ablation/`. How much of the
  channel information the source model uses, measured on Sentinel-1 alone.

Because there is no positive gap, "the share of the gap explained by polarisation"
is undefined, and #23 reports the swap drop on its own terms instead.
