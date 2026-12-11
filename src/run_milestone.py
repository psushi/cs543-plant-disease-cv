"""End-to-end milestone runner: Classical CV vs. Zero-Shot VLM vs. Vision Transformer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baseline_classical import run_classical_baseline
from src.baseline_vit import run_vit_baseline
from src.baseline_vlm import run_vlm_zeroshot_baselines
from src.data import DATA_DIR, RESULTS_DIR, load_local_subset, plot_dataset_overview


DISPLAY_NAMES = {
    "classical_cv": "Classical CV\n(HSV+Lab+LBP+HOG)",
    "vlm_clip_generic": "Zero-Shot VLM\n(CLIP Generic)",
    "vlm_clip_domain": "Zero-Shot VLM\n(CLIP Domain Prompts)",
    "vit_linear_probe": "Modern Transformer\n(ViT Linear Probe)",
}


def plot_comparison(all_metrics: Dict[str, dict], class_names: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [
        k
        for k in ["classical_cv", "vlm_clip_generic", "vlm_clip_domain", "vit_linear_probe"]
        if k in all_metrics
    ]
    labels = [DISPLAY_NAMES[k] for k in keys]

    # 1. Overall Kaggle metrics grouped bar chart
    metric_keys = [
        ("mean_f1_samples", "Mean F1 (Samples)"),
        ("micro_f1", "Micro F1 (Kaggle)"),
        ("macro_f1", "Macro F1"),
        ("mean_roc_auc", "Mean ROC-AUC"),
    ]
    x = np.arange(len(keys))
    width = 0.19

    fig, ax = plt.subplots(figsize=(max(7.5, 2.6 * len(keys)), 5.0))
    colors = ["#2b6cb0", "#38a169", "#dd6b20", "#805ad5"]
    for i, (mk, mlabel) in enumerate(metric_keys):
        vals = [all_metrics[k][mk] for k in keys]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width=width, label=mlabel, color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Score")
    ax.set_title(
        "Kaggle Plant Pathology 2021 (FGVC8) — Milestone Baseline Comparison",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(ncol=4, loc="upper center", frameon=True)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "comparison_overall.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Per-class F1 heatmap
    mat = np.array(
        [[all_metrics[k]["per_class_f1"][c] for c in class_names] for k in keys]
    )
    fig, ax = plt.subplots(figsize=(9.5, max(3.2, 0.9 * len(keys) + 1.5)))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=9.5)
    ax.set_yticks(np.arange(len(keys)))
    ax.set_yticklabels([DISPLAY_NAMES[k].replace("\n", " ") for k in keys], fontsize=9.5)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt_color = "white" if val > 0.6 else "black"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=9.5)
    fig.colorbar(im, ax=ax, label="Per-Class F1 Score")
    ax.set_title("Per-Class F1 Breakdown Across Paradigms", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "per_class_f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Plant Pathology 2021 milestone baselines")
    parser.add_argument("--vit-model", type=str, default="vit_tiny_patch16_224")
    parser.add_argument("--skip-vlm", action="store_true")
    args = parser.parse_args()

    class_names, train_paths, y_train, val_paths, y_val = load_local_subset(DATA_DIR)
    plot_dataset_overview(DATA_DIR, RESULTS_DIR)

    all_metrics: Dict[str, dict] = {}

    print("\n[1] Running Classical CV Baseline (HSV + CIELAB + LBP + HOG)...")
    all_metrics["classical_cv"], _ = run_classical_baseline(
        train_paths, y_train, val_paths, y_val, class_names
    )

    if not args.skip_vlm:
        print("\n[2] Running Zero-Shot VLM Baselines (OpenCLIP Generic vs. Domain)...")
        vlm_metrics, _ = run_vlm_zeroshot_baselines(val_paths, y_val, class_names)
        all_metrics.update(vlm_metrics)

    print(f"\n[3] Running Modern Vision Transformer Baseline ({args.vit_model} Linear Probe)...")
    all_metrics["vit_linear_probe"], _ = run_vit_baseline(
        train_paths, y_train, val_paths, y_val, class_names, model_name=args.vit_model
    )

    summary = {
        "dataset": "timm/plant-pathology-2021 (Kaggle Plant Pathology 2021 - FGVC8)",
        "train_samples": int(len(train_paths)),
        "val_samples": int(len(val_paths)),
        "class_names": class_names,
        "train_class_counts": {c: int(y_train[:, i].sum()) for i, c in enumerate(class_names)},
        "val_class_counts": {c: int(y_val[:, i].sum()) for i, c in enumerate(class_names)},
        "val_multilabel_fraction": round(float((y_val.sum(axis=1) > 1).mean()), 4),
        "results": all_metrics,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    plot_comparison(all_metrics, class_names, RESULTS_DIR)

    print("\n=== Milestone Benchmark Summary ===")
    header = f"{'Method':<34} | {'Mean F1':>8} | {'Micro F1':>8} | {'Macro F1':>8} | {'ROC-AUC':>8} | {'Time(s)':>7}"
    print(header)
    print("-" * len(header))
    for k in ["classical_cv", "vlm_clip_generic", "vlm_clip_domain", "vit_linear_probe"]:
        if k not in all_metrics:
            continue
        m = all_metrics[k]
        name = DISPLAY_NAMES[k].replace("\n", " ")
        print(
            f"{name:<34} | {m['mean_f1_samples']:>8.4f} | {m['micro_f1']:>8.4f} | "
            f"{m['macro_f1']:>8.4f} | {m['mean_roc_auc']:>8.4f} | {m['runtime_sec']:>7.1f}"
        )


if __name__ == "__main__":
    main()
