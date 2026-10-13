# Stage 02: running and interpreting the controlled comparison

Project experience: September 2025; repository experiment verification: October 2026.

I completed the three-group experiment and saved its configuration in [configs/experiment.json](configs/experiment.json). The run status is recorded in `outputs/controlled_v1/experiment_status.json`; a rerun should verify both `completed` status and complete artifacts for all groups. This guide explains how I organized the experiment and how to read its results.

## Experimental groups

| Name | Further training | Input augmentation |
|---|---|---|
| official | None | Fixed official checkpoint as the starting point |
| original_ft | Yes, 3 random seeds | Original RandAugment |
| augmented_ft | Yes, 3 random seeds | Same RandAugment + occlusion, blur, and brightness perturbations |

I initialized both trained groups from the same official checkpoint. Each run used 4,000 fixed places, 3 epochs, and batches of 8 places × 4 views: 500 steps per epoch and 1,500 steps per run. I used SGD with learning rate 0.0003 and the original MultiSimilarity loss/miner, froze the early backbone and its BatchNorm statistics, and trained layer3 and the MixVPR aggregator. Each training directory records configuration and code hashes.

I performed small-batch fine-tuning on a fixed subset, retaining the original network and loss. This does not reproduce the paper's full 80-epoch training. For each seed, both groups shared image sampling, order, and base RandAugment; extra perturbations used an independent random stream.

## Data locations

- `downloads/gsv-cities.zip`: complete official archive. An unfinished `.zip.part` file is not a complete ZIP.
- `downloads/gsv_asset_manifest.json`: archive byte count, source, and locally computed SHA256.
- `data/gsv_subset/train_manifest.json`: the 4,000 training places and their images.
- `data/gsv_subset/dev_manifest.json`: 500 places excluded from this fine-tuning, subsequently used to select the Stage 3 distillation coefficient.
- `data/gsv_subset/Images/`: all available views of the selected places.

To begin training sooner, I extracted the required files through public byte-range requests to the same official ZIP and verified each image's CRC and size. I also retained the complete archive. The manifests used for training remained unchanged; I recorded the complete archive's SHA256 separately after download.

GSV-Cities supplied the official checkpoint's pretraining data, so my dev split is held out only from this fine-tuning. I used all 607 SPEDTEST queries for fixed evaluation, without training, checkpoint selection, or hyperparameter tuning in this stage. Stage 3 also selected λ only on the development set. MSLS is outside the completed project scope.

## Running the complete comparison

Run in PowerShell from the project root:

```powershell
& .\.venv\Scripts\python.exe .\stage02_augmentation_baseline\run_experiment.py --download
```

The entry point downloads/prepares data as needed, verifies the official evaluation, runs six fine-tuning and evaluation jobs sequentially, and generates the comparison report. It checks model, code, configuration, and image fingerprints before reusing results. Incomplete training resumes from a saved checkpoint. Only one complete experiment process may use a given output directory at a time.

Use a new output directory when changing configuration or code, keeping results from different training budgets separate.

## File relationships

```text
run_experiment.py
  ├─ download_gsv.py / prepare_gsv.py     Official data download and place-level splits
  ├─ training.py                         Two groups × three seeds, fixed final step
  │    ├─ train_data.py                  Place/view sampling and paired augmentation streams
  │    └─ train_state.py                 Frozen layers and training-state save/recovery
  ├─ evaluate_robustness.py               Identical retrieval evaluation for each checkpoint
  │    └─ corruption.py                  Fixed query perturbations; clean gallery
  └─ report_results.py                   Three-group comparison, CSV, HTML, and charts
```

`augmentations.py` and `preview_augmentations.py` provide candidate transformations and previews. Formal training applies the same parameters through `train_data.py`, which also aligns base random augmentation across groups for each image.

## How I report Recall differences

1. **Drop caused by corruption** = clean-query Recall − corrupted-query Recall for the same model.
2. **Contribution of extra augmentation** = corrupted-query Recall of extra-augmentation fine-tuning − that of original-augmentation fine-tuning.
3. **Change from the official starting point** = corrupted-query Recall of the fine-tuned model − that of the official checkpoint. This includes the effect of continued training.

I report differences in **percentage points**. A change from 80% to 70% is a drop of 10 percentage points, or a relative decrease of 12.5%. The reports use percentage points to avoid conflating these quantities.

Evaluation conditions are clean images, 10/30/50% rectangular occlusion, Gaussian blur with sigma 1/2/3, and brightness ×0.5/0.75/1.25. Every group uses all 607 clean reference images and all 607 queries per condition. Images are first resized to 320×320, and all models receive identical perturbation positions and strengths.

## Outputs

- `outputs/controlled_v1/training/<variant>_seed<seed>/`: `last.ckpt`, configuration, per-step logs, and completion status.
- `outputs/controlled_v1/evaluations/<run>/`: Recall per condition, top-ten predictions per query, fixed corruption manifests, and provenance records.
- `outputs/controlled_v1/comparison/report.html`: complete offline report.
- `outputs/controlled_v1/comparison/robustness_comparison.png` / `.svg`: exportable result charts.
- `outputs/controlled_v1/comparison/comparison.csv` / `.json`: three-group means, standard deviations, and percentage-point differences.

The standard deviations describe 3 training seeds, not uncertainty across all possible street or weather conditions. The nine-corruption average covers only the nine fixed synthetic conditions.

## Connection to the completed Stage 3

I used this stage's augmentation baseline, data splits, checkpoints, and fixed evaluation inputs to compare the combined method in Stage 3. I completed development-set selection, three-seed training, and independent verification; see the [method transition](NEXT_STAGE_DISTILLATION.md). The final combined method improved Recall@1 by **8.79 percentage points** over original-augmentation fine-tuning under 50% rectangular occlusion on SPED. Distillation added **1.65 percentage points** over extra augmentation alone. I also retained the combined method's lower clean-image and nine-corruption average performance relative to extra augmentation in the [Stage 3 results](../stage03_feature_distillation/RESULTS.md). The project concludes with Stages 1–3; I am not proceeding to Stages 4/5.
