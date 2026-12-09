# Results

*Draft for issue #25. Metric: per-chip mean water IoU. NISAR data: 55 hand-labelled chips from one granule (18 June 2026). Single source checkpoint (seed 0) per arm.*

## Zero-shot transfer

Neither model shows a Sentinel-1 to NISAR drop. ResNet50 scores 0.429 on the Sen1Floods11 test split and 0.668 on NISAR; MaxViT scores 0.443 and 0.752. The datasets and labels differ, so this does not show that NISAR is an easier domain for the model in general.

| method (53 common chips) | water IoU | 95% interval |
|---|---|---|
| U-Net + ResNet50 | 0.668 | 0.582 to 0.748 |
| Otsu on HH | 0.728 | 0.645 to 0.802 |
| U-Net + MaxViT | 0.767 | 0.694 to 0.829 |
| Tuned -12 dB threshold (chosen on these labels) | 0.767 | 0.699 to 0.827 |

Otsu beats ResNet50 by 0.061 (interval -0.105 to -0.019 for ResNet50 minus Otsu). MaxViT and the tuned threshold are indistinguishable (difference 0.000, interval -0.012 to 0.013).

## Confusion analysis by reference class

The chips carry no land-cover layer, so a true land-cover breakdown is not available. The table gives the share of pixels each model calls water, by hand-label class, pooled over all 55 chips at zero-shot.

| reference class | ResNet50 | MaxViT |
|---|---|---|
| Open water (recall) | 83.6% | 92.0% |
| Non-water (false positive rate) | 1.7% | 4.6% |
| Suspected flooded vegetation (class 2, 2.35 M pixels, not scored) | 0.30% | 1.97% |

MaxViT finds more open water at the cost of more false positives (precision 0.921 against 0.966). Both models rarely call suspected flooded vegetation water. Because class 2 has no trusted label, this describes behaviour and is not an accuracy.

The same chips also show the class is not separable on backscatter alone: suspected flooded vegetation sits at -3.45 dB in HH against dry land's -5.02 dB, 1.58 dB apart with interquartile ranges that almost entirely overlap, while water sits about 14 dB below both. The full diagnostic is in `class2_diagnostic/`.

## Error by water fraction

| labelled water in chip | chips | ResNet50 | MaxViT | Otsu | tuned threshold |
|---|---|---|---|---|---|
| under 10% | 11 | 0.312 | 0.530 | 0.325 | 0.515 |
| 10 to 30% | 9 | 0.501 | 0.679 | 0.691 | 0.673 |
| 30 to 60% | 23 | 0.808 | 0.857 | 0.857 | 0.862 |
| 60% and over | 10 | 0.886 | 0.899 | 0.909 | 0.909 |

![Zero-shot IoU against water fraction](figures/iou_vs_water_fraction.png)

The methods differ mainly on chips with little water. Above 30% water they are within 0.08 of each other. ResNet50 falls below 0.3 on 10 of the 53 chips, Otsu on 8, MaxViT and the tuned threshold on 4 each. The bins are small and were chosen after seeing the data.

## Where each arm fails

![ResNet50 lowest-scoring chips](zero_shot/failures_resnet50.png)

![MaxViT lowest-scoring chips](zero_shot/failures_maxvit.png)

*In the label panels, yellow is water, white is excluded and purple is dry.*

Four chips score below 0.3 for both models:

| chip (suffix) | water fraction | what is seen |
|---|---|---|
| 003200_013200 | under 0.1% (14 pixels) | Almost nothing to find. |
| 004400_013200 | 0.1% (335 pixels) | Very small water bodies beside a narrow excluded channel; both models predict essentially nothing. |
| 012400_008000 | 2.0% | A large excluded area that is bright in HH, with a little scored water. Both models miss nearly all of it. |
| 005600_014000 | 23.6% | Large labelled water bodies with no visible counterpart in HH or HV. **Suspected label or alignment error.** |

- **ResNet50** is conservative when unadapted (on the 20 test chips: precision 0.957, recall 0.806).
- **MaxViT** is more balanced (0.905, 0.879) and holds up better on low-water chips.
- **Otsu** forces a two-class split. On near-uniform chips it separates speckle and marks large parts of the chip as water.

Chip 005600_014000 is in the test set and scores 0.000 for both arms at n=0 and n=35. Without it, the 19-chip means would be 0.666 to 0.767 (ResNet50) and 0.746 to 0.785 (MaxViT), n=0 to n=35. The headline numbers keep it in until the label is checked.

## CNN against transformer transfer

![Fine-tuning curves](figures/transfer_comparison.png)

| NISAR chips | ResNet50 | MaxViT | MaxViT minus ResNet50 (95% interval over chips) |
|---|---|---|---|
| 0 | 0.633 | 0.709 | +0.076 (+0.019 to +0.148) |
| 5 | 0.712 | 0.712 | +0.000 (-0.036 to +0.034) |
| 10 | 0.709 | 0.715 | +0.007 (-0.030 to +0.046) |
| 20 | 0.717 | 0.739 | +0.022 (-0.002 to +0.053) |
| 35 | 0.729 | 0.746 | +0.017 (-0.008 to +0.051) |

**Statement:** MaxViT transfers better than ResNet50 with no NISAR labels. With 5 or more fine-tuning chips, the 20-chip test set cannot separate the two. MaxViT is nominally ahead at 20 and 35 chips, but both intervals include zero.

From n=0 to n=35, ResNet50 gains 0.096 (0.048 to 0.158) and MaxViT 0.037 (0.006 to 0.081). ResNet50 gets 83% of its gain from the first 5 chips. A MaxViT run takes about five times as long.

For scale, the tuned threshold scores 0.720 on the same 20 chips. Only MaxViT at 20 and 35 chips and ResNet50 at 35 chips are nominally above it; this difference was not tested for the fine-tuned models.

## Polarisation sensitivity (Sentinel-1 only)

| test input | ResNet50 IoU | MaxViT IoU |
|---|---|---|
| VV, VH (as trained) | 0.429 | 0.443 |
| VH, VV (swapped) | 0.127 | 0.180 |
| VV, VV | 0.152 | 0.322 |
| VH, VH | 0.126 | 0.179 |

MaxViT depends less on the cross-polarised channel, a possible but untested reason for its better zero-shot score. The swap is harsher than the real VV/VH to HH/HV change, and there is no positive gap to apportion. An earlier run on three retrained ResNet50 checkpoints gave a smaller swap drop (0.147, against 0.299 here), so the size depends strongly on the checkpoint.

## Limitations

- One granule and one date. Chips overlap, so the intervals are likely too narrow.
- One source checkpoint per arm. Fine-tuning seeds do not cover source-training variation.
- Open water only is scored. Flooded forest, part of RQ1, is not evaluated.
- Inter-annotator water IoU on five calibration chips averaged 0.827 (0.695 to 0.970 by chip). Model differences on hard chips should be read against that.

## Supporting files

| result | source |
|---|---|
| Zero-shot, class table | `reports/zero_shot/`, `notebooks/05_zero_shot_nisar.ipynb` |
| Fine-tuning curves | `reports/rq2_finetune_resnet50/`, `reports/rq2_finetune_maxvit/`, `data/labels/rq2_splits.json` (copied from `feat/24-rq2-splits`, 02cd5a6) |
| Polarisation | `reports/polarisation_ablation/`, `docs/findings/rq3_polarisation_ablation.md` (copied from `feat/23-polarisation-ablation`, 2d56aee) |
| Water-fraction and paired comparisons, new figures | `scripts/error_by_regime.py` |
| Inter-annotator agreement | `docs/evidence/calibration_agreement.md` |

The training notebooks and code for the fine-tuning and polarisation runs remain on their source branches.
