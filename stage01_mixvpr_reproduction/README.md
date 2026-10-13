# Stage 01 — Reproducing the official MixVPR evaluation

Project experience: September 2025; repository experiment verification: October 2026.

I evaluated the official pretrained weights on the complete SPEDTEST dataset and built a traceable baseline for my augmentation and feature distillation experiments. I completed Stages 1–3. Under 50% rectangular occlusion on SPED, my final combined method improved Recall@1 by **8.79 percentage points** over fine-tuning with the original augmentation. See the [Stage 3 results](../stage03_feature_distillation/RESULTS.md) for the full comparison.

## Task and data

- Model: I used the official ResNet50 backbone with layer4 removed, followed by MixVPR, producing 4096-dimensional L2-normalized descriptors.
- Weights: I used the checkpoint published by the original authors, `1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L`.
- Data: I evaluated all 607 reference images and 607 query images in SPEDTEST.
- Matching protocol: reference and query images with the same filename represent the same camera location. Each query has exactly one correct reference. I did not use a neighboring-frame tolerance or a 25 m rule.
- I did not use SPEDTEST for training, checkpoint selection, or probability calibration.
- The paper's Table 1 reports SPED results of **85.2% R@1**, **92.1% R@5**, and **94.6% R@10** for the 4096D model. I saved my measured results in `outputs/`; the paper's numbers are reference values only.

## Directory layout

```text
stage01_mixvpr_reproduction/
  upstream/MixVPR/       Preserved official source files
  weights/              Official checkpoint
  downloads/            Original archives, sources, and SHA256 hashes
  data/SPEDTEST/        Dataset images and original documentation
  src/                  Lightweight PyTorch adapter, data loading, retrieval, and metrics
  tests/                Retrieval and ground-truth alignment checks
  outputs/              Measured features, metrics, per-query predictions, and reports
  download_assets.py
  evaluate.py
  doctor.py
  setup.ps1
```

## Running the evaluation

Run from the project root:

```powershell
& .\.venv\Scripts\python.exe .\stage01_mixvpr_reproduction\download_assets.py
& .\.venv\Scripts\python.exe .\stage01_mixvpr_reproduction\evaluate.py --dataset sped --device cuda --batch-size 16
```

Without a GPU, use `--device cpu --batch-size 4`. Windows defaults to `--workers 0` to avoid multiprocessing entry-point issues. The default for an 8 GB GPU is FP32 with batch size 16. Reduce the batch size if memory is limited; keep the input resolution and model unchanged.

To create a new environment:

```powershell
& .\stage01_mixvpr_reproduction\setup.ps1 -Python 'C:\path\to\python.exe'
```

The environment requires Python 3.12 and is isolated from global Python and other projects. PyTorch/CUDA uses official wheels; a separate full CUDA Toolkit installation is unnecessary.

## My implementation work

1. I imported the original `resnet.py` and `mixvpr.py` directly and wrapped them in `nn.Module`, avoiding legacy Lightning, timm, and FAISS dependencies that inference did not require.
2. I loaded the checkpoint with `weights_only=True` and `strict=True`. Missing keys or incompatible shapes stop execution, preventing randomly initialized parameters from entering the evaluation.
3. I resolved paths relative to the scripts, without machine-specific directories.
4. I implemented chunked, exact squared-L2 retrieval with the same mathematical definition as the original FAISS IndexFlatL2 search.
5. I recorded versions, hashes, parameters, per-query predictions, and failure cases automatically. Cached features are reused only with explicit `--reuse-cache` and matching weights, image contents, preprocessing, and model source files.

These contributions support reproducibility and execution. The network architecture and MixVPR method remain those of the original authors.

## Preprocessing differences

The official `GSVCitiesDataloader.py` uses **bilinear** interpolation for validation; the official `demo.py` uses **bicubic**. I chose the validation setting as my default: bilinear resizing, RGB, 320×320 inputs, and ImageNet mean/std normalization.

Run the bicubic comparison explicitly; it writes to a separate directory:

```powershell
& .\.venv\Scripts\python.exe .\stage01_mixvpr_reproduction\evaluate.py --dataset sped --interpolation bicubic
```

I retained both results and did not change the default based on SPEDTEST scores. The checkpoint used for the paper's table and the checkpoint released on GitHub may also differ.

## MSLS loader support and project scope

The [official image download page](https://www.mapillary.com/dataset/places) requires a login. I retained the public MixVPR metadata and MSLS loader support, but did not download MSLS images. External MSLS evaluation is outside the completed scope of Stages 1–3.

If images are available, set `--data-root` to the directory containing `train_val`:

```powershell
& .\.venv\Scripts\python.exe .\stage01_mixvpr_reproduction\evaluate.py --dataset msls --data-root 'D:\datasets\msls' --batch-size 16
```

The loader uses the official 18,871 reference images, 740 valid queries, `qIdx`, and `pIdx`. Missing images trigger an error. The evaluator does not silently reduce the gallery or alter ground truth.

## Verification

```powershell
Push-Location .\stage01_mixvpr_reproduction
& ..\.venv\Scripts\python.exe -m pytest -q
Pop-Location
```

I checked exact retrieval against independent NumPy distance calculations, query-level Recall with multiple positives, MSLS valid-query filtering, and rejection of missing pairs, among other cases.

## Interpreting the results

- R@1 is the fraction of queries whose first retrieved candidate is correct; it is not a confidence score.
- R@5 and R@10 are the fractions with a correct place among the first K candidates.
- In this stage, I reproduced evaluation with the official checkpoint. My augmentation baseline and combined method are documented in Stages 2 and 3.
- I limit the conclusions to SPED camera locations and the recorded synthetic perturbations. I did not perform full paper retraining, road-junction validation, or physical robot deployment.

See [SOURCES.md](SOURCES.md) for sources and attribution.
