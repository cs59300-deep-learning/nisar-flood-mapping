# Reports

Results committed alongside the code that produced them. Every score is water
IoU averaged over chips (`iou_water_per_chip_mean`) unless a file says
otherwise. `runs/` is gitignored, so a run that is not copied in here leaves no
trace in git.

- [`results_section.md`](results_section.md): the write-up — zero-shot transfer,
  confusion by reference class, error against water fraction, where each arm
  fails, the CNN/transformer comparison, polarisation, limitations (#25).
- [`unet_resnet50_seed0/`](unet_resnet50_seed0/): CNN source model on
  Sen1Floods11. Test 0.4291, Bolivia 0.4633, best epoch 43 (#19).
- [`unet_maxvit_seed0/`](unet_maxvit_seed0/): transformer source model on
  Sen1Floods11. Test 0.4434, Bolivia 0.4503, best epoch 46 (#20).
- [`zero_shot/`](zero_shot/): RQ1. Both source models, Otsu and a tuned dB
  threshold applied to 55 NISAR chips with no weight update, plus the paired
  comparison and failure figures (#22).
- [`rq2_finetune_resnet50/`](rq2_finetune_resnet50/) and
  [`rq2_finetune_maxvit/`](rq2_finetune_maxvit/): RQ2. Fine-tuning curves over
  0, 5, 10, 20 and 35 NISAR chips, three seeds per point, one directory per arm
  with the per-run JSON and the curve figure (#24).
- [`class2_diagnostic/`](class2_diagnostic/): what the two source models do with
  the label class that is never scored, suspected flooded vegetation, and how
  separable that class is in backscatter alone. Shares of pixels, not scores.
- [`polarisation_ablation/`](polarisation_ablation/): RQ3. Channel-permutation
  ablation on Sentinel-1, for three retrained ResNet50 seeds and for the
  published `seed0/best.pt` checkpoints of both arms (#23).
- [`figures/`](figures/): figures used by more than one report.

The protocol these follow, and the places where it was deviated from, are in
[`../docs/methods.md`](../docs/methods.md).
