# Notebooks

Each notebook clones the repo at a named branch and runs on a hosted GPU, so
nothing here depends on a local setup. They are committed **with their outputs**,
so a run's numbers can be read without re-running it.

| Notebook | What it does |
| --- | --- |
| `01_sen1floods11_sanity_check.ipynb` | Check the Sen1Floods11 download and splits before training |
| `02_train_unet_resnet50.ipynb` | Train the CNN source model (#19) |
| `03_train_unet_maxvit.ipynb` | Train the transformer source model (#20) |
| `04_labelling_colab.ipynb` | Prepare chips for hand labelling (#28) |
| `05_zero_shot_nisar.ipynb` | RQ1: both source models on NISAR, unadapted (#22) |
| `06_polarisation_ablation_colab.ipynb` | RQ3: VV/VH band-swap ablation (#23) |
| `07_rq2_finetune_resnet50.ipynb` | RQ2 fine-tuning curve, CNN arm (#24) |
| `08_rq2_finetune_maxvit.ipynb` | RQ2 fine-tuning curve, transformer arm (#24) |

The numbering follows the order of the pipeline: source models, then labels,
then the three research questions. The table is the agreed scheme for the
whole project, so a notebook may be listed here before the branch that adds it
has merged. Notebooks 07 and 08 are the same notebook
with a different arm selected in section 5, each committed with the outputs of
its own run.

Notebooks 05 to 08 need a Hugging Face token, because the chips, the label masks
and the source checkpoints are in the private `nisar-flood-mapping` organisation.
Put it in Colab Secrets or Kaggle Secrets under the name `HF_TOKEN` rather than
typing it into a cell, so it is not saved into the notebook.

Results are written to the relevant Hugging Face repository, then copied into
`reports/`. `runs/` is gitignored, so a run that is not copied out leaves no
trace in git.
