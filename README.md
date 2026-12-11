# VLMs vs. Classical and Deep CV for Plant Disease Detection

**Course:** UIUC CS 543 / ECE 549 (Fall 2026)  
**Authors:** Susheendhar Vijay (`sv74`), Sandesh Poudel (`spoudel2`)  
**Benchmark:** [Kaggle Plant Pathology 2021 (FGVC8)](https://www.kaggle.com/competitions/plant-pathology-2021-fgvc8) via Hugging Face [`timm/plant-pathology-2021`](https://huggingface.co/datasets/timm/plant-pathology-2021)  
**Primary Metric:** Kaggle Multi-Label Mean F1-Score (Samples F1, Micro F1, Macro F1, Mean ROC-AUC)

## Overview

This repository contains the complete reproducible source code for our CS 543 / ECE 549 final project comparing three computer vision paradigms on multi-label apple foliar disease recognition:

1. **Classical Computer Vision (`src/baseline_classical.py`):**
   - Global HSV + CIELAB color histograms + center statistics + uniform LBP texture + HOG with One-vs-Rest Logistic Regression.
   - Excess-Green (ExG) + Otsu + morphological closing + binary hole-filling foreground leaf segmentation with explicit pathology color ratios, evaluated with both Logistic Regression and Random Forest.
2. **Vision-Language Models (`src/baseline_vlm.py`):**
   - Strict zero-shot OpenCLIP (`ViT-B-32`, `laion2b_s34b_b79k`) comparing generic class-name prompts against agricultural symptom-description prompts.
   - Frozen OpenCLIP visual encoder linear probe to separate visual representation quality from zero-shot text-alignment calibration.
3. **Modern Deep Vision (`src/baseline_vit.py`):**
   - Frozen `resnet50` and `vit_tiny_patch16_224` (`timm`) linear probes with 5-fold OOF threshold calibration.
   - End-to-end 8-epoch fine-tuning of `vit_tiny_patch16_224` with class-weighted BCE loss and strict internal dev calibration.

## Reproducing All Results and Paper Figures

```bash
# Install dependencies with uv (Python 3.12)
uv sync

# 1. Stream and cache the reproducible 1,000-train / 400-validation split
uv run python -m src.data --train-size 1000 --val-size 400

# 2. Run all 9 models, label-efficiency curves, and qualitative failure analysis
uv run python -m src.run_final_experiments
```

## Source Code Structure

```text
├── pyproject.toml               # Project dependencies
├── README.md                    # Usage and reproduction instructions
└── src/
    ├── __init__.py
    ├── data.py                  # HF streaming loader, deterministic caching, EDA plots
    ├── metrics.py               # Unified Kaggle Mean F1, ROC-AUC, and OOF threshold tuning
    ├── baseline_classical.py    # Global & ExG leaf-segmented classical CV pipelines + stage visuals
    ├── baseline_vlm.py          # Zero-shot OpenCLIP (generic & domain prompts) + CLIP linear probe
    ├── baseline_vit.py          # ResNet-50/ViT-Tiny linear probes + end-to-end ViT fine-tuning
    └── run_final_experiments.py # Full 9-model benchmark runner, label-efficiency & error figures
```
