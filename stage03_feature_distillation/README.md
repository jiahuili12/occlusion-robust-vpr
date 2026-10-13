# Stage 03 · My combined augmentation and feature-distillation approach

Project experience: September 2025; repository experiment verification: October 2026. I preserve the actual training, evaluation and audit timestamps in the logs and `RESULTS.md`.

I implemented a combination of additional augmentation and feature distillation using the official MixVPR model, and evaluated it across three matched training seeds. **Under 50% synthetic occlusion on SPEDTEST, the combined approach achieved 68.75% mean Recall@1, improving on Stage 2 fine-tuning with the original augmentation (59.97%) by 8.79 percentage points.** I calculate the difference from unrounded results. This is the effect of the combined augmentation and distillation approach.

I also retain the additional-augmentation-only control. Relative to this group, the combined approach changes Recall@1 by +1.65 pp under 50% occlusion, −0.38 pp across the nine corruptions, and −0.88 pp on clean images. These results show an incremental benefit from distillation under heavy occlusion, but no further improvement in the nine-corruption mean. I report every condition and Recall@1/5/10 in `RESULTS.md`, including decreases.

## How I set up the A/B/C comparisons

| Group | Configuration | Role in the comparison |
|---|---|---|
| A | Stage 2 `original_ft`: fine-tuning with the original base RandAugment | Primary baseline for the combined approach |
| B | Stage 2 `augmented_ft`: base augmentation plus additional occlusion, blur and brightness perturbations | Measures the effect of additional augmentation |
| C | Stage 3 `distilled_ft`: B's augmented inputs plus a frozen-teacher feature constraint | Final combined approach |

I use C−A to describe the overall effect of the combined approach and C−B to assess the incremental effect of distillation beyond additional augmentation. A/B/C use the same training places, initialization, optimizer, training budget, paired seeds and SPEDTEST evaluation manifest. Student augmentation in B/C matches sample by sample. Because A and B/C also differ in whether additional perturbations are applied, I do not attribute the entire C−A gain to distillation.

## What I implemented

I reuse the official ResNet50 + MixVPR architecture for both teacher and student, producing 4096-dimensional place descriptors and initializing both from the same official checkpoint. I construct paired relatively clear/corrupted inputs and add a global-feature constraint to the place-matching objective.

```text
Training image → shared base RandAugment → frozen teacher → teacher descriptor
                                       └→ extra corruption → student → student descriptor
                                                                    ↓
                       Place-matching loss + λ × cosine distance to teacher descriptor
```

The teacher view retains base RandAugment but receives no additional targeted occlusion, blur or brightness perturbations, so it is relatively clear rather than completely unaugmented. I run the teacher in evaluation mode with FP32 forward passes and freeze both its parameters and BatchNorm statistics. Student inputs match the Stage 2 `extra` group.

I implemented `L = L_MultiSimilarity + λ × mean(1 − cosine(student_feature, teacher_feature))`. Teacher features provide the training targets; backpropagation updates the student parameters. Inference requires only the student, and I encode both the reference gallery and query images with the same student weights.

## My fixed experimental protocol

- I reuse Stage 2's 4,000 GSV places and 34,448 usable images, with 8 places × 4 views per batch. Each final model trains for 3 epochs and 1,500 steps, using seeds `190223 / 190224 / 190225`.
- I completed the full 1,500-step `λ=0` control and verified exact equality of every student parameter and buffer with the saved Stage 2 B model. I also verified that the teacher state remained unchanged in the final distillation runs.
- I use 500 development places held out from this fine-tuning run. Earlier capture months provide gallery images; different panoramas from later months provide queries. These places may have been used in official pretraining.
- I compare `λ=0.1 / 0.5 / 1.0` only on the development set. Clean Recall@1 may fall at most 1 pp below the development B control. Among eligible candidates, I select the highest nine-corruption mean Recall@1, breaking ties in favour of the smaller λ. If all candidates fail, I use the prespecified order of clean Recall@1, corrupted mean Recall@1, then smaller λ, and retain the record of the failed constraint.
- I fixed `λ=1` and the selection hash before Stage 3 SPEDTEST evaluation. Evaluation uses 607 reference images and 607 query images, covering the clean condition and nine fixed corruptions. Stage 2 SPED scores were already known, but I did not use Stage 3 SPED scores to select λ.

I used 4,500 steps for the three candidates, reused the selected candidate's first seed, and trained the other two seeds for 3,000 steps in total. The full λ=0 check added 1,500 steps, bringing this stage to 9,000 new optimization steps. Each final model has the same training-step budget; teacher forward passes and tuning still increase total compute.

## Running and verifying the experiment

I run the following commands from PowerShell in the project root, using the existing `.venv` and prepared data.

```powershell
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\run_experiment.py'
```

The entry point checks existing artifacts and resumes from valid checkpoints. Once training is complete, I use the following command to reuse the models for evaluation and report checks. The locked experiment configuration must remain unchanged in the same output directory.

```powershell
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\run_experiment.py' --evaluation-only
```

I separate the artifact audit from documentation generation. First, I independently recompute hit rates from saved predictions, summary differences and λ selection, and check the training and export artifacts. I then generate the result note only from completed experiments with passed audits.

```powershell
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\audit_results.py' --experiment-dir '.\stage03_feature_distillation\outputs\c2c_v1' --output '.\stage03_feature_distillation\outputs\c2c_v1\audit.json'
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\write_results_note.py' --run-root '.\stage03_feature_distillation\outputs\c2c_v1' --stage2-summary '.\stage02_augmentation_baseline\outputs\controlled_v1\comparison\comparison.json' --project-experience-date 'September 2025' --output '.\stage03_feature_distillation\RESULTS.md'
```

My generator reads A/B from the existing Stage 2 `comparison.json` and B/C from the Stage 3 summary. It checks both stage audits, the shared evaluation manifest, common source hashes and three matched seeds before recomputing every table value. B must refer to the same evaluation artifact in both reports. I retain the existing checks for completion, λ=0 equivalence, the selection hash, teacher integrity and student export; the generator does not rerun network inference. `--project-experience-date` controls only the date in the CV narrative, leaving log and artifact timestamps unchanged. To read the original project from another directory, set `VPR_PROJECT_ROOT` or pass explicit absolute paths.

## Retrieving places with the exported student

I implemented a retrieval entry point that uses only the student. In this example, the query comes from `query` and the gallery uses only `ref`:

```powershell
& '.\.venv\Scripts\python.exe' '.\stage03_feature_distillation\student_retrieval.py' --query '.\stage01_mixvpr_reproduction\data\SPEDTEST\query\0000000.jpg' --gallery-root '.\stage01_mixvpr_reproduction\data\SPEDTEST\ref' --output '.\stage03_feature_distillation\outputs\c2c_v1\deployment\retrieval_example.json' --top-k 5
```

This command loads the exported student, re-encodes the gallery and query with the same weights, and returns the five nearest candidates. A smaller squared Euclidean distance means the descriptors are closer; it is not a probability of correctness. I use the single-query example to check the workflow and the full Recall evaluation to measure performance.

## Files and evidence

| File | Purpose |
|---|---|
| `configs/experiment.json` | Candidate λ values, seeds, budget and selection rule |
| `paired_data.py` | Teacher/student paired views I implemented |
| `distillation.py` | Frozen teacher and cosine feature constraint |
| `train_distillation.py` | Joint place-matching and distillation training, with checkpoint recovery |
| `prepare_dev.py` / `data/dev_protocol.json` | Development retrieval pairs across capture months and their protocol |
| `evaluate_dev.py` / `evaluate_sped.py` | Development-set selection and fixed SPEDTEST evaluation |
| `report_distillation.py` | Original B/C three-seed report and paired differences |
| `audit_results.py` / `write_results_note.py` | Independent artifact audit and A/B/C result note |
| `student_retrieval.py` | Gallery re-encoding and retrieval using only the student |
| `outputs/c2c_v1/selection.json` | Frozen development-set selection and hashes |
| `outputs/c2c_v1/checks/lambda_zero_equivalence.json` | Full-budget λ=0 equivalence check |
| `outputs/c2c_v1/audit.json` | Independent artifact audit with status `passed` |
| `outputs/c2c_v1/comparison/report.html` | Illustrated report of the combined approach and incremental comparison |
| `outputs/c2c_v1/deployment/student.ckpt` | Exported weights containing only the student |

My completed project covers Stages 1–3: reproduction and evaluation, augmentation controls, and the combined approach with ablation comparisons. External MSLS street-scene evaluation, confidence calibration, error-risk estimation and robot deployment are outside the completed scope. Means and standard deviations across three seeds do not establish statistical significance, and fixed synthetic corruptions do not represent every real-world occlusion scenario.

I reuse the MixVPR architecture and official weights and draw on established feature-distillation ideas. My work is the combined implementation, paired inputs, training constraint and controlled evaluation. See `SOURCES.md` for method and code attribution.
