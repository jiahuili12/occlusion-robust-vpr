# My Run and Reproduction Guide

**Project experience: September 2025; repository experiment verification: October 2026.** I preserve the actual execution timestamps in logs and metric files.

I have completed Stages 1–3. My [project summary](RESULTS.md) and [complete Stage 3 results](stage03_feature_distillation/RESULTS.md) can be read without retraining. To view an HTML report from GitHub, download it and open it in a local browser; GitHub does not render the report as a webpage.

## Setting Up a Fresh Windows Checkout

I use Python 3.12 and Git. From a PowerShell terminal in the project root, I first confirm that `python` resolves to Python 3.12, then create the local environment, install the additional training dependencies, and download the official Stage 1 weights and SPEDTEST assets:

```powershell
python --version
powershell -ExecutionPolicy Bypass -File .\stage01_mixvpr_reproduction\setup.ps1 -Python python
& '.\.venv\Scripts\python.exe' -m pip install -r '.\stage02_augmentation_baseline\requirements.txt'
& '.\.venv\Scripts\python.exe' '.\stage01_mixvpr_reproduction\download_assets.py'
```

The setup script creates `.venv`, checks out the pinned upstream MixVPR revision, installs dependencies, and checks the environment. If `python` points to another version, I pass the Python 3.12 executable to `-Python`. The script also supports `-CpuOnly` for a CPU installation; my reported training experiments used a GPU. CPU setup does not reproduce their runtime.

These commands prepare the environment and Stage 1 assets. They do not download my trained Stage 2/3 checkpoints or recreate the complete GSV training artifacts. I keep selected small reports in GitHub, while datasets, weights, feature arrays, and `.venv` remain local. Evaluation-only runs, audits, student retrieval, and documentation regeneration require the relevant complete local artifacts; the published small reports alone are insufficient. See [the GitHub publishing guide](GITHUB_GUIDE.md) and the individual stage READMEs for the artifact layout and full experiment workflows.

## My Python and VS Code Entry Points

I use the project-local interpreter:

```text
.venv\Scripts\python.exe
```

In VS Code, I select this file through `Ctrl+Shift+P` → `Python: Select Interpreter` → `Enter interpreter path...`. The `Tasks: Run Task` menu calls the same interpreter directly; no environment activation or separate image-augmentation plugin is required.

| VS Code task | Purpose I configured |
|---|---|
| `Stage 01: check GPU environment` | Check dependencies and GPU availability |
| `Stage 01: evaluate full SPEDTEST` | Reproduce the full evaluation of the official checkpoint |
| `Stage 02: complete experiment` | Run or resume both augmentation arms, each with three seeds |
| `Stage 02: evaluation only` | Evaluate the completed Stage 2 models |
| `Stage 03: complete distillation experiment` | Run or resume distillation, development-set selection, three-seed evaluation, and export |
| `Stage 03: evaluate selected students` | Reuse completed Stage 3 training and valid evaluation artifacts |
| `Stage 03: preview teacher student pairs` | Generate previews of actual teacher and student training views |
| `Project: refresh descriptions and results` | Regenerate the project summary and first-person HTML presentation from saved results, without training |

I preserve the original data, weights, and verification logic. The final task updates presentation only. After using a stage's original report generator, I can run it again to restore the consistent first-person presentation.

## Commands I Retain

I run the following commands from the project root in PowerShell. The `&` operator invokes the quoted executable path without activating the environment. Stage 2/3 commands require their completed local training and evaluation artifacts.

```powershell
# Evaluate the official checkpoint.
& '.\.venv\Scripts\python.exe' '.\stage01_mixvpr_reproduction\evaluate.py'

# Evaluate the completed Stage 2 models.
& '.\.venv\Scripts\python.exe' '.\stage02_augmentation_baseline\run_experiment.py' --evaluation-only

# Evaluate the selected Stage 3 students.
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\run_experiment.py' --evaluation-only
```

With the complete local artifacts available, I independently audit Stage 3 and regenerate the result descriptions in this order:

```powershell
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\audit_results.py' --experiment-dir '.\stage03_feature_distillation\outputs\c2c_v1' --output '.\stage03_feature_distillation\outputs\c2c_v1\audit.json'
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\write_results_note.py'
& '.\.venv\Scripts\python.exe' '.\refresh_documentation.py'
```

I generate completion summaries only after the required audits report `passed`. The root documentation refresh also checks the passed Stage 2 audit, matching evaluation manifests, and the Stage 3 selection lock. I allow only one experiment process per output directory; a changed configuration or training implementation requires a new experiment directory.

## How My Files Connect

```text
Stage 1: evaluate.py
  -> src/data.py / src/model.py / src/metrics.py
  -> descriptors, rankings, Recall, and retrieval examples

Stage 2: run_experiment.py
  -> download_gsv.py / prepare_gsv.py
  -> training.py -> train_data.py / train_state.py
  -> evaluate_robustness.py -> report_results.py

Stage 3: run_experiment.py
  -> prepare_dev.py
  -> train_distillation.py -> paired_data.py / distillation.py
  -> evaluate_dev.py -> selection.json
  -> evaluate_sped.py -> report_distillation.py -> student weights

Completed results
  -> audit_results.py -> write_results_note.py
  -> refresh_documentation.py -> root RESULTS.md and HTML presentation
```

In Stage 3, I feed the frozen teacher the base RandAugment view and the student the same view with additional corruption. The student shares its input settings with the Stage 2 additional-augmentation arm; cosine feature supervision is the added objective.

## My Exported Student Model

I export the student from the preselected seed190223 run to `stage03_feature_distillation/outputs/c2c_v1/deployment/student.ckpt`. With that local checkpoint and the dataset available, this example loads only the student and uses the same weights to encode the query and the full reference gallery:

```powershell
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\student_retrieval.py' --query '.\stage01_mixvpr_reproduction\data\SPEDTEST\query\0000000.jpg' --gallery-root '.\stage01_mixvpr_reproduction\data\SPEDTEST\ref' --output '.\stage03_feature_distillation\outputs\c2c_v1\deployment\retrieval_example.json' --top-k 5
```

I verified that this example's top-five results match the formal evaluation. Output distances are squared Euclidean distances between descriptors, not correctness probabilities. My current project does not include risk calibration or real-robot navigation.

## Data and Artifacts I Retain Locally

| Location | Contents |
|---|---|
| `stage02_augmentation_baseline/downloads/gsv-cities.zip` | Complete official dataset archive |
| `stage02_augmentation_baseline/data/gsv_subset/` | Images and manifests for 4,000 training places and 500 development places |
| `stage02_augmentation_baseline/outputs/controlled_v1/` | Original-recipe and additional-augmentation checkpoints, per-query predictions, and summaries |
| `stage03_feature_distillation/data/dev_protocol.json` | My fixed development protocol using images from different capture months |
| `stage03_feature_distillation/outputs/c2c_v1/selection.json` | Development-set selection, candidate results, and hashes |
| `stage03_feature_distillation/outputs/c2c_v1/` | Distillation models, evaluations, audits, figures, and student export |

I keep the completed project scope at Stages 1–3. Hard-negative analysis, match-risk calibration, and other extensions are not pending tasks for this project.
