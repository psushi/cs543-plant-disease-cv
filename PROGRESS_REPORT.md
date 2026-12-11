# CS 543 / ECE 549 Progress Report

### 1. List of group members
- `<Your Name> (<your_netid>@illinois.edu)`
- `<Teammate Name> (<teammate_netid>@illinois.edu)`

### 2. Informative project title
Vision-Language Models vs. Traditional Computer Vision for Agricultural Image Analysis

### 3. What you have done to date
We selected a Kaggle agricultural computer vision benchmark, Plant Pathology 2021 (FGVC8), which is a multi-label apple leaf disease classification task evaluated by Mean F1-Score, and set up a reproducible Python codebase and evaluation harness. On an initial prototype subset (300 train / 150 validation images), we ran a pretrained Vision Transformer (`vit_tiny_patch16_224`) linear-probe baseline, achieving 0.74 Mean F1 (0.92 ROC-AUC), to validate our pipeline end-to-end. Our minimum goal is a clean comparison and error analysis across classical CV, modern vision models, and VLMs on one agricultural benchmark; our maximum goal is to explore prompting/domain knowledge effects and additional models or tasks if time permits.

### 4. How you did it
We built a lightweight PyTorch/`timm`/`scikit-learn` pipeline that loads labeled leaf images from `timm/plant-pathology-2021` and computes Kaggle multi-label F1 and ROC-AUC metrics. For our initial baseline, we extracted frozen pretrained ViT embeddings and fit a multi-label logistic regression classifier with cross-validated thresholds on the training split.

### 5. Changes to your intentions
Rather than spanning multiple agricultural tasks and datasets from the start, we narrowed our initial focus to a single Kaggle plant disease benchmark (Plant Pathology 2021, FGVC8) so we have standardized expert labels and an official competition metric as a clear judge. We are keeping our scope flexible so we can refine the exact models or add a second task later depending on our findings.

### 6. What might go wrong
Main challenges include class imbalance and multi-label thresholding on harder disease categories, ensuring a fair comparison between zero-shot VLMs and supervised baselines, and managing compute/API limits when scaling up. To mitigate this, we started with a small end-to-end prototype and will prioritize completing one thorough comparison before expanding to additional experiments.
