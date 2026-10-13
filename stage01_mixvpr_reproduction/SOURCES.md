# Sources and reproduction scope

Project experience: September 2025; repository experiment verification: October 2026.

I reproduced evaluation using the public methods, weights, and data below, retaining third-party attribution and original files. My work covers execution adaptation, asset verification, retrieval evaluation, and per-query reporting. I credit the original authors for MixVPR and the dataset.

## MixVPR

- Amar Ali-bey, Brahim Chaib-draa, Philippe Giguère. **MixVPR: Feature Mixing for Visual Place Recognition. WACV 2023.**
- Official code I used: [MixVPR](https://github.com/amaralibey/MixVPR).
- Commit I pinned: `4043915cef24818003ece1a8112bc8a24e69abe0`.
- Paper and Table 1: [full paper](https://arxiv.org/html/2303.02190v1).
- Official weights I used: [released checkpoint](https://drive.google.com/file/d/1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L/view).
- I used and preserved the upstream model source files directly. The pinned upstream version has no explicit LICENSE file; I have not assigned a new license to those source files or weights.

## SPEDTEST

- I used the archive referenced by the SALAD authors and the VPR dataset downloader: [SPEDTEST.zip](https://surfdrive.surf.nl/files/index.php/s/sbZRXzYe3l0v67W/download?path=%2F&files=SPEDTEST.zip).
- Download and filename-pairing reference: [VPR-datasets-downloader](https://github.com/gmberton/VPR-datasets-downloader/blob/main/download_sped.py).
- Reference I used to cross-check ground truth independently: [SALAD SPED documentation](https://github.com/serizba/salad/tree/main/datasets/SPED).
- I retained the original citation from the archive's `ReadMe.txt`: Chen, Liu, Sa, Ge and Chli, **Learning Context Flexible Attention Model for Long-Term Visual Place Recognition**, IEEE Robotics and Automation Letters 3(4), 4015–4022, 2018.
- I preserved dataset attribution and the original archive. I do not assume the model repository's terms apply to dataset images.

## Scope of my work

The paper's SPED 4096D scores (85.2/92.1/94.6) are reference values only. I record measured metrics, file hashes, runtime versions, and per-query predictions in this repository. This stage evaluates a pretrained checkpoint; it does not reproduce the full 80-epoch GSV-Cities training procedure. My subsequent 4,000-place fine-tuning and final combined method are documented in the [Stage 2 results](../stage02_augmentation_baseline/RESULTS.md) and [Stage 3 results](../stage03_feature_distillation/RESULTS.md). The completed project covers Stages 1–3.
