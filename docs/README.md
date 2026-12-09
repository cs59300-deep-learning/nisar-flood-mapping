# Docs

Project documentation. Research papers live in `../documents/`.

## Protocol and status

- [Methods and fallback ladder](methods.md): the frozen protocol — resolved
  decisions, models, evaluation rules, and the places where what was run
  deviates from what was planned. Read the **Deviation** entries before quoting
  any number from this project.
- [Project status](project_status.md): what is finished, the results so far,
  and the limitations to state in the report.

## Data and preprocessing

- [Data sources](data_sources.md): Sen1Floods11, NISAR GCOV, MERIT Hydro HAND
  and the published wetland reference, with provenance for each.
- [Radiometry](radiometry.md): gamma-nought to dB, the -40 dB floor, and the
  sigma-nought against gamma-nought difference between the two domains.
- [NISAR validity mask](validity_mask.md): product mask semantics, application,
  per-granule coverage, and comparison with the zero/floor heuristic.
- [HAND methods](hand_methods.md): the HAND product, tiles, processing and
  canopy correction (#13).
- [Stage calibration](stage_calibration.md): turning Manaus gauge height into a
  HAND inundation threshold, and where that approximation breaks (#14).

## Labelling

- [Labelling protocol](labelling_protocol.md): class scheme, evidence hierarchy,
  edge cases and worked examples for the hand-labelled gold set.
- [Labelling checklist](labelling_checklist.md): one page to keep open while
  labelling - the per-polygon decision order and the mistakes that are easy to make.
- [Labelling commands](labelling_commands.md): the exact commands each member
  runs to cut their assigned chips, seed annotations and export masks.
- [Labelling tooling](labelling_tooling.md): QGIS setup, annotation and mask
  formats, and the export that puts labels on the chip grid.
- [Labelling flowchart](labelling_flowchart.md): the same decision order as a
  diagram.

## Experiments

- [RQ2 splits](rq2_splits.md): how the 20-chip test split and the nested,
  stratified adaptation subsets were built, and why stratification matters at
  these sizes (#24).
- [RQ3 polarisation ablation](findings/rq3_polarisation_ablation.md): the
  channel-permutation finding, both runs (#23).
- [Class-2 diagnostic](../reports/class2_diagnostic/README.md): what the models
  do with suspected flooded vegetation, the class excluded from every metric,
  and why it is not separable from dry land on this scene.

## Evidence

- [Evidence index](evidence/README.md): the artefacts behind each acceptance
  criterion for the reference layers (#13).
- [Inter-annotator agreement](evidence/calibration_agreement.md): mean pairwise
  water IoU 0.827 over 30 pairs on five calibration chips — the ceiling any
  model score is read against (#29).
- [Stage0 against the gold set](evidence/stage0_vs_gold.md): the terrain-only
  rule scored on the hand-labelled chips, 0.4318 at the calibrated threshold
  and 0.5516 at its best possible one (#14).

Results live in [`../reports/`](../reports/).
