# Notebooks

Each notebook clones the repo at a named branch and runs on a hosted GPU, so
nothing here depends on a local setup. They are committed **with their outputs**,
so a run's numbers can be read without re-running it.

| Notebook | What it does |
| --- | --- |
| `01_sen1floods11_sanity_check.ipynb` | Check the Sen1Floods11 download and splits before training |
| `02_train_unet_resnet50.ipynb` | Train the CNN source model (#19) |
| `03_labelling_colab.ipynb` | Prepare chips for hand labelling (#28) |
| `05_rq2_finetune_resnet50.ipynb` | RQ2 fine-tuning curve, CNN arm (#24) |
| `06_rq2_finetune_maxvit.ipynb` | RQ2 fine-tuning curve, transformer arm (#24) |

The two RQ2 notebooks are the same notebook with a different arm selected in
section 5; each is committed with the outputs of its own run. Number 04 is left
for the MaxViT training notebook and the renumbered labelling notebook arriving
with #20.

Notebook 05 and 06 need a Hugging Face token, because the chips, the label masks
and the source checkpoints are in the private `nisar-flood-mapping` organisation.
Put it in Colab Secrets or Kaggle Secrets under the name `HF_TOKEN` rather than
typing it into a cell, so it is not saved into the notebook.

Results are written to the arm's Hugging Face repository under `rq2_finetune/`,
then copied into `reports/`. `runs/` is gitignored, so a run that is not copied
out leaves no trace in git.
