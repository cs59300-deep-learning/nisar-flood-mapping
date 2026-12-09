# Class-2 diagnostic: suspected flooded vegetation

Label class 2, suspected flooded vegetation, is excluded from every metric in
this project (`../../docs/methods.md`, section 4.4). It cannot be confirmed from
the radar alone and no reference layer verifies it, so there is no IoU for it —
not a low one, none at all. It is 16.7% of the labelled area.

This directory holds the two things that can be measured without verified
labels, over all 55 labelled chips and both published source checkpoints
(`seed0/best.pt` for each arm).

Reproduce with:

```
python scripts/class2_diagnostic.py
```

## Backscatter by labelled class

Median [p25, p75] in dB, pooled over all 55 chips.

| labelled class | HH | HV | pixels |
|---|---|---|---|
| water | -17.81 [-19.08, -16.32] | -22.44 [-23.56, -21.22] | 4,359,670 |
| suspected flooded vegetation | -3.45 [-5.20, -1.84] | -9.98 [-11.44, -8.64] | 2,352,980 |
| dry | -5.02 [-6.64, -3.42] | -10.21 [-11.84, -8.83] | 7,371,542 |

Suspected flooded vegetation sits 1.58 dB brighter than dry land in HH and
0.23 dB brighter in HV, with interquartile ranges that almost entirely overlap.
On this scene the class is not separable from dry land on radiometry alone. The
HH offset is in the direction double-bounce predicts, so the signal is not
absent, but it is far smaller than the roughly 14 dB that separates water from
both — which is why a plain Otsu threshold matches the best model on open water
(`../zero_shot/`).

## Share of each labelled class the model calls water

Zero-shot, argmax over the two output classes, no weight update.

| labelled class | ResNet50 | MaxViT |
|---|---|---|
| water (recall) | 83.55% | 91.95% |
| suspected flooded vegetation | 0.30% | 1.97% |
| dry (false positive rate) | 1.72% | 4.51% |

Each row is a separate group of pixels. The models have two outputs, water and
not-water, so within a row the water share and its complement are the whole
group: MaxViT calls 1.97% of flooded-vegetation pixels water and 98.03% not
water.

Both models treat suspected flooded vegetation essentially as dry land, which
is what training on open water only would predict. MaxViT's higher share on the
class tracks its higher share on dry land too (4.51% against 1.72%), so it
reflects a looser water decision overall rather than detection of flooded
vegetation.

## Limitations

- The class-2 flags were drawn partly from this same imagery, so the labels and
  this measurement are not independent.
- "Suspected" was never verified against any reference layer, so none of this
  establishes that the flagged pixels are flooded.
- One granule, one date. The figures describe this scene.
- These are shares of pixels, not accuracies. No row can be read as a score.

## Files

- `class2_diagnostic.json` — the figures above, with raw pixel counts.
- `../../scripts/class2_diagnostic.py` — the script that produces it.
