# Stage 02 measured results: conventional augmentation baseline

Project experience: September 2025; repository experiment verification: October 2026.

Verification run date: **2026-10-12**. I retained the official checkpoint as the starting point, fine-tuned with original and extra augmentation across three seeds each, and evaluated all seven models. **The complete comparison is finished.** My subsequent Stage 3 combined method is documented in the [final results](../stage03_feature_distillation/RESULTS.md). The metrics below retain this experiment's recorded results.

## Measured performance

I measured **Recall@1 (%)** on the complete SPEDTEST dataset: 607 clean reference images and 607 queries per condition. Both fine-tuned groups report the mean ± sample standard deviation across three training seeds. The official checkpoint was not retrained and has one fixed result.

| Query condition | Official fixed weights | Original-augmentation fine-tuning | Extra-augmentation fine-tuning | Extra-augmentation gain (pp) |
|---|---:|---:|---:|---:|
| Clean images | 84.68 | 84.84 ± 0.29 | 85.12 ± 0.10 | +0.27 |
| Occlusion 10% | 82.54 | 83.31 ± 0.19 | 83.36 ± 0.33 | +0.05 |
| Occlusion 30% | 77.27 | 77.27 ± 0.16 | 79.13 ± 0.19 | +1.87 |
| Occlusion 50% | 59.64 | 59.97 ± 1.03 | 67.11 ± 0.53 | +7.14 |
| Gaussian blur σ=1 | 81.88 | 81.77 ± 0.19 | 83.20 ± 0.33 | +1.43 |
| Gaussian blur σ=2 | 71.66 | 69.96 ± 0.25 | 73.64 ± 0.00 | +3.68 |
| Gaussian blur σ=3 | 51.73 | 50.41 ± 0.29 | 59.58 ± 0.38 | +9.17 |
| Brightness ×0.5 | 83.20 | 84.18 ± 0.16 | 85.01 ± 0.16 | +0.82 |
| Brightness ×0.75 | 84.68 | 84.68 ± 0.16 | 84.73 ± 0.25 | +0.05 |
| Brightness ×1.25 | 84.02 | 84.29 ± 0.25 | 84.73 ± 0.10 | +0.44 |

I define the contribution of extra augmentation as extra-augmentation fine-tuning minus original-augmentation fine-tuning. **The gain is 7.14 percentage points under 50% occlusion and 9.17 under strong blur at σ=3; clean-image performance changes by +0.27 percentage points.** These comparisons share initialization, data, training steps, base augmentation, and evaluation inputs.

Conditions with higher means than original-augmentation fine-tuning: Clean images, Occlusion 10%, Occlusion 30%, Occlusion 50%, Gaussian blur σ=1, Gaussian blur σ=2, Gaussian blur σ=3, Brightness ×0.5, Brightness ×0.75, Brightness ×1.25. Conditions with lower means: none. Individual seeds still vary. The three-seed standard deviations are not confidence intervals for general street-scene performance, and I do not claim statistical significance.

Mean Recall@1 across the nine synthetic corruptions is **75.18%** for the official checkpoint, **75.09%** for original-augmentation fine-tuning, and **77.83%** for extra-augmentation fine-tuning. This average covers only these nine fixed stress tests, not all weather, viewpoints, or real occlusions.

## Drop caused by corruption

I report the drops below in **percentage points**, calculated as clean Recall minus corrupted Recall for the same model. Smaller values indicate less degradation in that condition.

| Condition | Official drop | Original-augmentation drop | Extra-augmentation drop |
|---|---:|---:|---:|
| Occlusion 30% | 7.41 | 7.58 | 5.99 |
| Occlusion 50% | 25.04 | 24.88 | 18.01 |
| Gaussian blur σ=3 | 32.95 | 34.43 | 25.54 |
| Brightness ×0.5 | 1.48 | 0.66 | 0.11 |

The gain from extra augmentation and the drop from clean-query performance measure different effects. Changes relative to the official checkpoint also include continued training and cannot be attributed entirely to extra augmentation.

## Data and training budget

- I downloaded the complete GSV-Cities ZIP: 23,419,022,875 bytes (approximately 23.4 GB). I extracted only the selected place subset, retaining all available views for each place.
- Training: 4,000 places and 34,448 available images. Development: 500 places and 4,306 images. Place IDs and image files do not overlap between the splits.
- Each fine-tuning group used three seeds: 190223, 190224, 190225. Each run used 3 epochs and 1,500 steps, with 8 places × 4 views per step. Each epoch sampled 16,000 images, rather than visiting all saved images.
- I used MixVPR ResNet50/4096D, MultiSimilarity loss/miner, and SGD with learning rate 0.0003. I froze stem/layer1/layer2 and their BatchNorm statistics, training layer3 and the aggregator. I used the fixed final checkpoint without selecting weights from SPEDTEST scores.
- Extra augmentation included random rectangular occlusion (5–30% area), Gaussian blur (σ=0.2–2.0), and brightness changes (×0.6–1.4), added to the original RandAugment. Probabilities and other settings are in the configuration.
- I completed **controlled fine-tuning on a fixed subset with small batches and equal training budgets**, retaining the original network and loss. This does not reproduce the paper's full 80-epoch GSV-Cities training.
- I used SPEDTEST only for fixed evaluation. The GSV development places may have appeared in official pretraining and are held out only from this fine-tuning. MSLS is outside this experiment's scope.

## Charts, per-query results, and verification

![Recall and corruption-related drops for the three groups](outputs/controlled_v1/comparison/robustness_comparison.png)

- [Complete offline HTML report](outputs/controlled_v1/comparison/report.html): Recall@1/5/10, group differences, and training seeds.
- [CSV results](outputs/controlled_v1/comparison/comparison.csv) / [complete JSON](outputs/controlled_v1/comparison/comparison.json).
- [Independent result audit](outputs/controlled_v1/audit.json): checks the 1,500-step records of six runs, independently recomputes 127,470 hit values from 42,490 prediction rows, and verifies all Recall values, means, standard deviations, and group differences.
- Local archive/subset cross-check: `data/gsv_subset/subset_full_archive_crosscheck.json`, available after local preparation. All 38,754 images passed ZIP member, CRC, size, and split-fingerprint checks.
- Model checkpoints and logs are in `outputs/controlled_v1/training/`; per-query top-ten predictions and perturbation records are in `outputs/controlled_v1/evaluations/`.

The experiment verification record reports 41 relevant research-code tests passed and 1 skipped because of Windows symbolic-link permissions. I also completed a real-image training smoke run, full training, and independent result recomputation. These checks belong to the recorded verification run.

## Rerunning and viewing the completed Stage 3

Run the following command from the project root to validate and reuse completed results. Use a separate output directory for changes to data or training budgets, preserving this baseline.

```powershell
& .\.venv\Scripts\python.exe .\stage02_augmentation_baseline\run_experiment.py --evaluation-only
```

See [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md) for entry points and file relationships. In Stage 3, I completed the frozen teacher, same-image paired inputs, development retrieval split, and distillation training. I selected λ only on the development set; see the [method transition](NEXT_STAGE_DISTILLATION.md).

Combining extra augmentation and feature distillation yielded **68.75%** Recall@1 under 50% rectangular occlusion on SPED, compared with **59.97%** for this stage's original-augmentation fine-tuning: **+8.79 percentage points**, calculated from unrounded means. Distillation added **1.65 percentage points** over extra augmentation alone. Relative to extra augmentation, clean-image and nine-corruption average performance changed by **−0.88** and **−0.38** percentage points, respectively. The full comparison is in the [Stage 3 results](../stage03_feature_distillation/RESULTS.md).

The project concludes with Stages 1–3; I am not proceeding to Stages 4/5. My completed work covers controlled fine-tuning on a 4,000-place subset and fixed SPED evaluation. It does not include full paper retraining, external MSLS validation, risk calibration, or physical navigation.
