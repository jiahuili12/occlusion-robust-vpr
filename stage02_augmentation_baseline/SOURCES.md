# Methods and data sources

Project experience: September 2025; repository experiment verification: October 2026.

I built this controlled fine-tuning experiment on existing methods and public data, distinguishing the original authors' contributions from my experimental implementation.

- Original method, backbone, aggregator, and training recipe: [MixVPR — WACV 2023](https://github.com/amaralibey/MixVPR). I preserved its source in Stage 1 at commit `4043915cef24818003ece1a8112bc8a24e69abe0`.
- Training images and geographic/capture metadata: [GSV-Cities](https://github.com/amaralibey/gsv-cities) and the [author-provided Kaggle dataset](https://www.kaggle.com/datasets/amaralibey/gsv-cities).
- Loss and pair-mining implementation: [PyTorch Metric Learning](https://kevinmusgrave.github.io/pytorch-metric-learning/), version 2.9.0. I retained the MultiSimilarity loss and miner parameters from the original MixVPR code.
- Image transformations: [torchvision 0.21](https://docs.pytorch.org/vision/0.21/transforms.html), including the original RandAugment and added conventional RandomErasing, GaussianBlur, and brightness perturbations.
- SPEDTEST evaluation images and matching pairs: see the Stage 1 [SOURCES.md](../stage01_mixvpr_reproduction/SOURCES.md) and its asset manifest.

I completed a controlled comparison of continued training. My contributions are the data split, augmentation configuration, training and evaluation implementation, and result verification. I did not introduce a new architecture or invent the existing augmentation methods.

I adapted the original recipe of 120 places × 4 images and up to 80 epochs to a local experiment: 8 places × 4 views, 4,000 selected places, 3 epochs, 3 random seeds, learning rate 0.0003, 50 warmup steps, frozen early BatchNorm statistics, and explicitly shuffled global place batches. Both trained groups used the same adaptations. The trainable components remained layer3 and the MixVPR aggregator, and I retained the original loss and miner settings. I did not use SPED scores to choose checkpoints or tune this stage.

I subsequently combined extra augmentation with feature distillation in Stage 3, selecting the distillation coefficient on 500 development places excluded from this fine-tuning. See the [final results](../stage03_feature_distillation/RESULTS.md) for the combined effect and the incremental contribution of distillation. The completed project covers Stages 1–3.
