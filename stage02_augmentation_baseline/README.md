# Stage 02 — Conventional augmentation baseline

Project experience: September 2025; repository experiment verification: October 2026.

I implemented a controlled comparison of **fixed official weights, original-augmentation fine-tuning, and extra-augmentation fine-tuning**, preserving the Stage 1 weights and results. I then completed the combination of extra augmentation and feature distillation in Stage 3. Under 50% rectangular occlusion on SPED, that combined method improved Recall@1 by **8.79 percentage points** over this stage's original-augmentation fine-tuning. See the [Stage 3 results](../stage03_feature_distillation/RESULTS.md). The project concludes with Stages 1–3; I am not proceeding to Stages 4/5.

- [Measured results](RESULTS.md)
- [Complete three-group comparison](outputs/controlled_v1/comparison/report.html)
- [Experiment and results guide](EXPERIMENT_GUIDE.md)
- [How I extended the baseline in the completed Stage 3](NEXT_STAGE_DISTILLATION.md)

I completed evaluation of the official starting point and all six fine-tuning runs. Their status is recorded in `outputs/controlled_v1/experiment_status.json`. A rerun should verify both `completed` status and the presence of every group's artifacts.

## What the three groups measure

Original MixVPR already uses **RandAugment(num_ops=3)**, which includes brightness and other changes. I therefore set up this comparison:

| Experiment | Starting weights | Training inputs | Runs |
|---|---|---|---:|
| `official` | Fixed official checkpoint | No further training | 1 evaluation |
| `original_ft` | Same official checkpoint | Original RandAugment | 3 training seeds |
| `augmented_ft` | Same official checkpoint | Same RandAugment + specified occlusion, blur, and brightness changes | 3 training seeds |

The contribution of extra augmentation is **augmented_ft minus original_ft**. Each fine-tuned group's difference from official also includes the effect of continued training. I retain clean-query performance and all condition-level differences to keep those effects distinguishable.

## Data and experiment scope

| Dataset | Use | Size and notes |
|---|---|---|
| GSV-Cities train subset | Fine-tuning both groups | 4,000 places; 34,448 available images |
| GSV-Cities dev subset | Stage 3 parameter selection | 500 places; 4,306 images; excluded from this fine-tuning |
| SPEDTEST | Fixed evaluation linked to the first stage | 607 queries; 607 references; excluded from training, tuning, and checkpoint selection |
| MSLS | Outside the completed scope | **No MSLS images or results in this experiment** |

I downloaded the complete official GSV-Cities ZIP to `downloads/gsv-cities.zip`: **23,419,022,875 bytes**, with locally computed SHA256 `5d570d16a4f64a52c6e2ea6bed23da677b36ed8a8dbcb9d5a20e86862fa4bae9`. The download used `.zip.part` while incomplete. The complete archive passed cross-checks against all **38,754 extracted train/dev images**, recorded in `data/gsv_subset/subset_full_archive_crosscheck.json`. I extracted every available view of the selected places, without unpacking or training on the full dataset.

To start training sooner, I extracted the required images through public byte-range requests to that same official ZIP and checked each member's CRC and size. The full ZIP downloaded in the background and was checked again on completion. I fixed the training manifests before formal training, preserved them after the complete download, and retained data sources and per-image verification records.

- `data/gsv_subset/train_manifest.json` and `dev_manifest.json`: places, paths, cities, split seed, and data sources.
- `data/gsv_subset/Images/`: images used in this experiment.
- `downloads/gsv_asset_manifest.json`: complete archive download record.

**The dev split is held out only from this fine-tuning experiment.** GSV-Cities supplied the official model's pretraining data, so its development places may have been seen during pretraining. SPEDTEST revisits of fixed camera locations also do not establish performance at unseen road junctions or in physical navigation.

Sources: [GSV-Cities official project](https://github.com/amaralibey/gsv-cities), [official Kaggle dataset](https://www.kaggle.com/datasets/amaralibey/gsv-cities), and [MixVPR official code](https://github.com/amaralibey/MixVPR). I retain the [official MSLS entry point](https://www.mapillary.com/dataset/places) as a source reference; I did not use MSLS images in this project.

## Equal training budgets

I fixed the settings in [configs/experiment.json](configs/experiment.json):

- Seeds: 190223, 190224, 190225.
- 3 epochs per run; 8 places × 4 views per step, giving batch size 32.
- 500 steps per epoch, **1,500 steps** per run; 6 runs across both trained groups.
- Identical network, initialization, training manifest, place/view sampling, and base-augmentation random stream; an independent stream for extra perturbations.
- SGD with learning rate 0.0003; original MultiSimilarity loss/miner settings.
- Frozen stem, layer1, and layer2 parameters and BatchNorm running statistics; trainable layer3 and MixVPR aggregator.
- Mixed-precision training forward passes with FP32 metric-learning loss; FP32 evaluation throughout.
- Fixed final checkpoint at step 1,500, without SPEDTEST-based checkpoint selection or early stopping.

Each visit to a place samples only 4 views, so one epoch does not read all saved images. **34,448 is the total number of available images, not the number necessarily processed per epoch.**

I carried out controlled fine-tuning on a fixed subset with small batches, retaining the original network and loss. I did not reproduce the paper's full 80-epoch recipe. The batch budget, learning rate, and freezing strategy are documented local adaptations applied equally to both groups.

## Training perturbations and fixed evaluation conditions

I fixed the augmentation settings in `configs/augmentation.json` using the installed torchvision package. Extra perturbations are generated during training without overwriting source images.

| Extra training operation | Fixed setting | Interpretation |
|---|---|---|
| RandomErasing | 50% probability; area 5%–30% | Synthetic rectangular occlusion; not a model of every real vehicle or pedestrian occlusion |
| GaussianBlur | 30% probability; sigma 0.2–2.0 | Gaussian blur; not every form of motion blur |
| Brightness | 50% probability; factor 0.6–1.4 | Random darkening or brightening on top of the same base augmentation |

I defined separate **fixed evaluation conditions** for repeatability:

1. Clean images.
2. 10%, 30%, and 50% rectangular occlusion, also recording the actual areas after pixel rounding.
3. Gaussian blur with sigma 1, 2, and 3, applied after resizing to 320×320 with a 21-pixel kernel.
4. Brightness factors ×0.5, ×0.75, and ×1.25.

Every condition uses all 607 queries and the same 607 **clean reference images**. Query ID, condition, and fixed seed 20261012 determine perturbation positions, identically across models. Some evaluation severities exceed the extra training perturbations to probe performance under stronger corruption; they were not selected through tuning.

The reported nine-condition average covers only these nine synthetic corruptions. The standard deviation across 3 seeds reflects training randomness in this experiment, not uncertainty across all street scenes. Recall is not model confidence.

## Running the experiment

Run in PowerShell from the project root:

```powershell
& .\.venv\Scripts\python.exe .\stage02_augmentation_baseline\run_experiment.py --download
```

Alternatively, use the VS Code task `Stage 02: complete experiment`. Completed artifacts are reused after hash and configuration checks; unfinished training resumes from a saved checkpoint. Only one experiment instance may use an output directory at a time.

To evaluate and summarize completed models only:

```powershell
& .\.venv\Scripts\python.exe .\stage02_augmentation_baseline\run_experiment.py --evaluation-only
```

The corresponding VS Code task is `Stage 02: evaluation only`.

To preview perturbations without training:

```powershell
& .\.venv\Scripts\python.exe .\stage02_augmentation_baseline\preview_augmentations.py
```

## Main files and outputs

| File or directory | Purpose |
|---|---|
| `run_experiment.py` | Download/preparation, training, evaluation, summaries, recovery, and validation |
| `download_gsv.py` / `prepare_gsv.py` | Archive download, place-level splits, and image checks |
| `training.py` | Controlled fine-tuning with the original network and metric-learning loss |
| `train_data.py` | Distinct places per batch, multiple views per place, and paired base augmentation |
| `train_state.py` | Freezing strategy, checkpoints, and optimizer/random-state recovery |
| `evaluate_robustness.py` / `corruption.py` | FP32 full-gallery retrieval, fixed query corruptions, and per-query records |
| `report_results.py` | Three-group, three-seed summaries with means, standard deviations, and percentage-point differences |
| `augmentations.py` / `preview_augmentations.py` | Candidate transforms and visual previews; no formal training |
| `outputs/controlled_v1/training/` | Per-seed checkpoints, configurations, logs, and completion status |
| `outputs/controlled_v1/evaluations/` | 10-condition metrics, top10 matches, corruption manifests, and verification records per model |
| `outputs/controlled_v1/comparison/` | Offline HTML, CSV, JSON, and PNG/SVG charts |

I summarize this stage in [RESULTS.md](RESULTS.md) and the [comparison report](outputs/controlled_v1/comparison/report.html). See [NEXT_STAGE_DISTILLATION.md](NEXT_STAGE_DISTILLATION.md) for the teacher, student, paired inputs, loss, and budget used in the completed Stage 3.
