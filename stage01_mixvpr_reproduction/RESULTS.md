# Stage 01 measured results

Project experience: September 2025; repository experiment verification: October 2026.

Verification run date: **2026-10-12**. I evaluated the authors' released checkpoint on all of SPEDTEST and established a reproducible place-retrieval baseline. The date and metrics below refer to that verification run.

## Measured performance

I used the official ResNet50 + MixVPR checkpoint with 4096-dimensional descriptors to evaluate all **607 reference images and 607 query images**. Each query searched the complete reference gallery, using the dataset's ground truth to determine correct matches.

| Setting | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Paper: MixVPR 4096D on SPED | 85.2% | 92.1% | 94.6% |
| My default: bilinear | **84.68%** | **92.26%** | **94.73%** |
| Preprocessing comparison: bicubic | 84.35% | 92.59% | 94.56% |

In my default run, **514 / 560 / 575 queries** retrieved the correct place within the top 1 / 5 / 10 candidates. Recall@1 measures the proportion whose first candidate is correct.

The paper values come from [MixVPR Table 1](https://arxiv.org/html/2303.02190v1). I retained the authors' bilinear validation preprocessing as my default. Their demonstration code uses bicubic, so I saved a separate comparison without selecting the default from test-set scores.

**Reproduction gap:** my default Recall@1 is about **0.52 percentage points** below the paper, while the other two metrics are close. Changing interpolation did not close the gap. I have not isolated its cause, so I report this as evaluation of the released checkpoint and retain the discrepancy. Dependency or checkpoint differences remain possible explanations to investigate.

## Results and rerun command

- [Offline illustrated report](outputs/sped_bilinear/report.html): correct and incorrect retrieval examples.
- [Three-column comparison image](outputs/sped_bilinear/retrieval_examples.jpg): query, first retrieved candidate, and correct reference.
- [Raw metrics and run settings](outputs/sped_bilinear/metrics.json).
- [Top-ten predictions for every query](outputs/sped_bilinear/predictions.csv).
- [Raw metrics for the bicubic comparison](outputs/sped_bicubic/metrics.json).

Run from a PowerShell terminal at the project root:

```powershell
& .\.venv\Scripts\python.exe .\stage01_mixvpr_reproduction\evaluate.py --dataset sped --batch-size 16 --interpolation bilinear
```

Alternatively, in VS Code select `Ctrl+Shift+P` → `Tasks: Run Task` → `Stage 01: evaluate full SPEDTEST`.

## Environment and verification

- GPU: NVIDIA GeForce RTX 3070 Ti; FP32; batch size 16.
- Python 3.12.14; PyTorch 2.6.0+cu124; torchvision 0.21.0+cu124.
- I pinned the original repository to `4043915cef24818003ece1a8112bc8a24e69abe0`, preserved the backbone and MixVPR aggregator, and loaded all weights strictly.
- I verified checkpoint and dataset archive sizes and SHA256 hashes. All 607 image pairs and the official ground truth passed integrity checks.
- **7 tests passed**, covering exact retrieval, Recall with multiple positives, SPED pairing, MSLS valid-query indices, missing matches, and incomplete evaluation sets; `pip check` also passed.
- See [environment.lock.txt](environment.lock.txt) for dependency versions. Download sources and checksums are recorded in the local file `downloads/asset_manifest.json`, available after local preparation.

## My contribution and scope

I completed **evaluation reproduction with a public pretrained model and the supporting experiment infrastructure**. My additions include Windows/GPU setup, batched inference, strict asset and dataset validation, exact retrieval, optional feature caching with source fingerprints, per-query results, and visual reports. I preserved the original network architecture.

I fixed this official model as the starting point for later comparisons. In Stage 2, I fine-tuned on a 4,000-place subset; in Stage 3, I implemented and evaluated the combination of extra augmentation and feature distillation. SPEDTEST contains camera-location images captured under different times and appearance conditions. These results do not establish performance at road junctions or in physical navigation. Full GSV-Cities retraining, external MSLS evaluation, risk calibration, and robot deployment are outside the completed scope.

The project concludes with Stages 1–3. I report the augmentation baseline under equal training budgets in the [Stage 2 results](../stage02_augmentation_baseline/RESULTS.md), and the final combined method in the [Stage 3 results](../stage03_feature_distillation/RESULTS.md): **+8.79 percentage points** over original-augmentation fine-tuning under 50% rectangular occlusion on SPED. Distillation adds **1.65 percentage points** over extra augmentation alone in that condition. I also report the combined method's lower clean-image and nine-corruption average performance relative to extra augmentation, rather than generalizing the gain to every condition. SPEDTEST remained a fixed evaluation set. I am not proceeding to Stages 4/5.
