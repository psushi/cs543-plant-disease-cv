"""Full CS 543 / ECE 549 final benchmark suite:
Classical CV (Global, ExG Segmented LR/RF) vs. OpenCLIP VLM (Zero-Shot Generic,
Zero-Shot Domain Prompts, Linear Probe) vs. Modern Deep Vision (ResNet-50 Probe,
ViT-Tiny Probe, End-to-End Fine-Tuned ViT-Tiny), plus sample-efficiency curves
and qualitative failure-case visualizations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.baseline_classical import (
    fit_eval_linear_probe,
    run_classical_baseline,
    save_classical_stage_figure,
)
from src.baseline_vit import run_timm_probe, run_vit_finetune
from src.baseline_vlm import run_vlm_suite
from src.data import DATA_DIR, RESULTS_DIR, load_local_subset, plot_dataset_overview
from src.metrics import binarize_predictions

MODEL_ORDER = [
    "classical_global_lr",
    "classical_seg_lr",
    "classical_seg_rf",
    "vlm_clip_generic",
    "vlm_clip_domain",
    "vlm_clip_probe",
    "resnet50_probe",
    "vit_tiny_probe",
    "vit_tiny_finetuned",
]

DISPLAY_NAMES = {
    "classical_global_lr": "Classical CV (Global + LR)",
    "classical_seg_lr": "Classical CV (ExG Seg + LR)",
    "classical_seg_rf": "Classical CV (ExG Seg + RF)",
    "vlm_clip_generic": "Zero-Shot CLIP (Generic)",
    "vlm_clip_domain": "Zero-Shot CLIP (Domain)",
    "vlm_clip_probe": "CLIP ViT-B/32 (Linear Probe)",
    "resnet50_probe": "ResNet-50 (Linear Probe)",
    "vit_tiny_probe": "ViT-Tiny/16 (Linear Probe)",
    "vit_tiny_finetuned": "ViT-Tiny/16 (Fine-Tuned)",
}

PARADIGM_COLORS = {
    "classical_global_lr": "#a0aec0",
    "classical_seg_lr": "#718096",
    "classical_seg_rf": "#4a5568",
    "vlm_clip_generic": "#f6ad55",
    "vlm_clip_domain": "#dd6b20",
    "vlm_clip_probe": "#c05621",
    "resnet50_probe": "#4299e1",
    "vit_tiny_probe": "#2b6cb0",
    "vit_tiny_finetuned": "#1a365d",
}


def run_sample_efficiency(
    feature_sets: Dict[str, tuple[np.ndarray, np.ndarray]],
    y_train: np.ndarray,
    y_val: np.ndarray,
    class_names: Sequence[str],
    sizes: Sequence[int] = (30, 60, 120, 250, 500, 1000),
    seeds: Sequence[int] = (42, 43, 44),
) -> Dict[str, Dict[str, dict]]:
    """Measure Mean F1 and ROC-AUC as a function of labeled training set size N."""
    n_total = len(y_train)
    valid_sizes = [s for s in sizes if s <= n_total]
    if n_total not in valid_sizes:
        valid_sizes.append(n_total)

    curve: Dict[str, Dict[str, dict]] = {k: {} for k in feature_sets}
    for name, (X_tr, X_va) in feature_sets.items():
        for n in valid_sizes:
            f1s, aucs = [], []
            run_seeds = [seeds[0]] if n == n_total else list(seeds)
            for sd in run_seeds:
                rng = np.random.default_rng(sd)
                if n == n_total:
                    sub_idx = np.arange(n_total)
                else:
                    # Ensure at least 2 positives per class when available
                    chosen = set()
                    for c in range(y_train.shape[1]):
                        pos = np.where(y_train[:, c] == 1)[0]
                        if len(pos) > 0:
                            pick = rng.choice(pos, size=min(2, len(pos)), replace=False)
                            chosen.update(int(x) for x in pick)
                    remaining = [i for i in range(n_total) if i not in chosen]
                    need = max(0, n - len(chosen))
                    extra = rng.choice(remaining, size=min(need, len(remaining)), replace=False)
                    sub_idx = np.array(sorted(chosen.union(int(x) for x in extra)))

                # Guard against 5-fold splits when n is small by skipping if any class absent
                if np.any(y_train[sub_idx].sum(axis=0) == 0):
                    continue
                m, _ = fit_eval_linear_probe(
                    X_tr[sub_idx],
                    y_train[sub_idx],
                    X_va,
                    y_val,
                    class_names=class_names,
                    C=0.5 if "classical" not in name else 0.2,
                    classifier_type="logreg",
                    seed=sd,
                )
                f1s.append(m["mean_f1_samples"])
                aucs.append(m["mean_roc_auc"])
            curve[name][str(n)] = {
                "mean_f1": round(float(np.mean(f1s)), 4),
                "std_f1": round(float(np.std(f1s)), 4),
                "mean_auc": round(float(np.mean(aucs)), 4),
                "std_auc": round(float(np.std(aucs)), 4),
            }
    return curve


def plot_overall_comparison(all_metrics: Dict[str, dict], out_path: Path) -> None:
    keys = [k for k in MODEL_ORDER if k in all_metrics]
    labels = [DISPLAY_NAMES[k] for k in keys]
    y = np.arange(len(keys))
    h = 0.36

    mean_f1 = [all_metrics[k]["mean_f1_samples"] for k in keys]
    mean_auc = [all_metrics[k]["mean_roc_auc"] for k in keys]

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    b1 = ax.barh(y - h / 2, mean_f1, height=h, label="Kaggle Mean F1 (Samples)", color="#2b6cb0")
    b2 = ax.barh(y + h / 2, mean_auc, height=h, label="Mean ROC-AUC", color="#ed8936")

    for bar, v in zip(b1, mean_f1):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)
    for bar, v in zip(b2, mean_auc):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Validation Score")
    ax.set_title(
        "Kaggle Plant Pathology 2021 (FGVC8): Paradigm Comparison (n=1000 Train / 400 Val)",
        fontsize=11.5,
        fontweight="bold",
        pad=26,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=2,
        frameon=True,
        fontsize=9,
    )
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_heatmap(
    all_metrics: Dict[str, dict], class_names: Sequence[str], out_path: Path
) -> None:
    keys = [k for k in MODEL_ORDER if k in all_metrics]
    mat = np.array([[all_metrics[k]["per_class_f1"][c] for c in class_names] for k in keys])

    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_xticklabels([c.replace("_", "\n") for c in class_names], fontsize=9.5)
    ax.set_yticks(np.arange(len(keys)))
    ax.set_yticklabels([DISPLAY_NAMES[k] for k in keys], fontsize=9.5)

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            color = "white" if val > 0.58 else "black"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, label="Per-Class F1 Score")
    ax.set_title("Per-Class F1 Score Breakdown Across All Evaluated Methods", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_sample_efficiency(
    curve: Dict[str, Dict[str, dict]],
    zs_generic_f1: float,
    zs_domain_f1: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    style = {
        "classical_seg_lr": ("Classical CV (ExG Seg + LR)", "#4a5568", "s-"),
        "vlm_clip_probe": ("CLIP ViT-B/32 (Linear Probe)", "#dd6b20", "^-"),
        "resnet50_probe": ("ResNet-50 (Linear Probe)", "#3182ce", "D-"),
        "vit_tiny_probe": ("ViT-Tiny/16 (Linear Probe)", "#1a365d", "o-"),
    }
    for key, (label, color, fmt) in style.items():
        if key not in curve:
            continue
        xs = sorted(int(k) for k in curve[key].keys())
        ys = [curve[key][str(x)]["mean_f1"] for x in xs]
        es = [curve[key][str(x)]["std_f1"] for x in xs]
        ax.errorbar(xs, ys, yerr=es, fmt=fmt, color=color, linewidth=2.0, markersize=6, capsize=3, label=label)

    ax.axhline(
        zs_domain_f1,
        color="#c05621",
        linestyle="--",
        linewidth=1.6,
        label=f"Zero-Shot CLIP Domain Prompts (0 labels: {zs_domain_f1:.3f})",
    )
    ax.axhline(
        zs_generic_f1,
        color="#f6ad55",
        linestyle=":",
        linewidth=1.6,
        label=f"Zero-Shot CLIP Generic Prompts (0 labels: {zs_generic_f1:.3f})",
    )

    ax.set_xscale("log")
    ax.set_xticks([30, 60, 120, 250, 500, 1000])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(0.15, 0.92)
    ax.set_xlabel("Number of Labeled Training Images (log scale)")
    ax.set_ylabel("Validation Kaggle Mean F1 (Samples)")
    ax.set_title("Label Efficiency: Supervised Paradigms vs. Zero-Shot VLM", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_failure_cases(
    val_paths: Sequence[Path],
    y_val: np.ndarray,
    class_names: Sequence[str],
    probs_by_model: Dict[str, np.ndarray],
    metrics_by_model: Dict[str, dict],
    out_path: Path,
) -> List[dict]:
    """Select 6 informative qualitative examples (agreements, disagreements, and hard failures)."""
    preds: Dict[str, np.ndarray] = {}
    for k in ["classical_seg_lr", "vlm_clip_domain", "vit_tiny_finetuned"]:
        m = metrics_by_model[k]
        thresh = m.get("thresholds", np.full(len(class_names), m.get("zero_shot_threshold", 0.28)))
        preds[k] = binarize_predictions(probs_by_model[k], thresholds=thresh, ensure_non_empty=True)

    def _lbl_str(vec: np.ndarray) -> str:
        names = [class_names[i].replace("frog_eye_leaf_spot", "frog_eye").replace("powdery_mildew", "mildew") for i in np.where(vec == 1)[0]]
        return ", ".join(names)

    def _exact(pred_row: np.ndarray, true_row: np.ndarray) -> bool:
        return bool(np.array_equal(pred_row, true_row))

    chosen: List[tuple[str, int]] = []
    used: set[int] = set()

    def _pick(tag: str, cond) -> None:
        for i in range(len(val_paths)):
            if i not in used and cond(i):
                chosen.append((tag, i))
                used.add(i)
                return

    # 1. All fail on multi-label co-occurrence
    _pick(
        "Multi-label miss",
        lambda i: y_val[i].sum() >= 2
        and not _exact(preds["vit_tiny_finetuned"][i], y_val[i]),
    )
    # 2. Fine-tuned ViT succeeds, Classical & Zero-Shot VLM fail
    _pick(
        "ViT wins (subtle lesion)",
        lambda i: _exact(preds["vit_tiny_finetuned"][i], y_val[i])
        and not _exact(preds["classical_seg_lr"][i], y_val[i])
        and not _exact(preds["vlm_clip_domain"][i], y_val[i])
        and y_val[i, class_names.index("healthy")] == 0,
    )
    # 3. Zero-Shot VLM succeeds where Classical CV fails
    _pick(
        "Zero-shot VLM wins",
        lambda i: _exact(preds["vlm_clip_domain"][i], y_val[i])
        and not _exact(preds["classical_seg_lr"][i], y_val[i])
        and y_val[i, class_names.index("healthy")] == 0,
    )
    # 4. Classical CV succeeds on visual color/texture class
    _pick(
        "Classical CV succeeds",
        lambda i: _exact(preds["classical_seg_lr"][i], y_val[i])
        and y_val[i, class_names.index("healthy")] == 0,
    )
    # 5. Hard `complex` failure across models
    _pick(
        "Ambiguous complex leaf",
        lambda i: y_val[i, class_names.index("complex")] == 1
        and not _exact(preds["vit_tiny_finetuned"][i], y_val[i]),
    )
    # 6. Scab vs. Frog-eye confusion
    _pick(
        "Fine-grained confusion",
        lambda i: (
            y_val[i, class_names.index("scab")] == 1
            or y_val[i, class_names.index("frog_eye_leaf_spot")] == 1
        )
        and not _exact(preds["vit_tiny_finetuned"][i], y_val[i]),
    )

    # Pad if fewer than 6
    for i in range(len(val_paths)):
        if len(chosen) >= 6:
            break
        if i not in used and not _exact(preds["vit_tiny_finetuned"][i], y_val[i]):
            chosen.append(("Validation failure", i))
            used.add(i)

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    records = []
    for slot, (tag, idx) in enumerate(chosen[:6]):
        ax = axes[slot // 3, slot % 3]
        img = Image.open(val_paths[idx]).convert("RGB")
        ax.imshow(img)
        gt_s = _lbl_str(y_val[idx])
        c_s = _lbl_str(preds["classical_seg_lr"][idx])
        v_s = _lbl_str(preds["vlm_clip_domain"][idx])
        t_s = _lbl_str(preds["vit_tiny_finetuned"][idx])
        ax.set_title(
            f"{tag} (Val #{idx})\nGT: {gt_s}\nClass: {c_s} | VLM: {v_s}\nViT-FT: {t_s}",
            fontsize=8.5,
            loc="left",
        )
        ax.axis("off")
        records.append(
            {
                "case": tag,
                "val_idx": idx,
                "gt": gt_s,
                "classical_seg_lr": c_s,
                "vlm_clip_domain": v_s,
                "vit_tiny_finetuned": t_s,
            }
        )

    fig.suptitle(
        "Qualitative Error & Disagreement Analysis Across Paradigms",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return records


def main() -> None:
    class_names, train_paths, y_train, val_paths, y_val = load_local_subset(DATA_DIR)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_dataset_overview(DATA_DIR, RESULTS_DIR)
    save_classical_stage_figure(val_paths, y_val, class_names, RESULTS_DIR / "classical_stages.png")

    all_metrics: Dict[str, dict] = {}
    all_probs: Dict[str, np.ndarray] = {}

    print("\n[1/7] Classical CV (Global HSV+Lab+LBP+HOG + LR)...")
    m, p, _, _ = run_classical_baseline(
        train_paths, y_train, val_paths, y_val, class_names, segmented=False, classifier_type="logreg"
    )
    all_metrics["classical_global_lr"] = m
    all_probs["classical_global_lr"] = p

    print("\n[2/7] Classical CV (ExG Leaf-Segmented + LR)...")
    m, p, X_tr_seg, X_va_seg = run_classical_baseline(
        train_paths, y_train, val_paths, y_val, class_names, segmented=True, classifier_type="logreg"
    )
    all_metrics["classical_seg_lr"] = m
    all_probs["classical_seg_lr"] = p

    print("\n[3/7] Classical CV (ExG Leaf-Segmented + Random Forest)...")
    m, p, _, _ = run_classical_baseline(
        train_paths,
        y_train,
        val_paths,
        y_val,
        class_names,
        segmented=True,
        classifier_type="rf",
        precomputed=(X_tr_seg, X_va_seg),
    )
    all_metrics["classical_seg_rf"] = m
    all_probs["classical_seg_rf"] = p

    print("\n[4/7] OpenCLIP VLM Suite (Zero-Shot Generic, Zero-Shot Domain, Linear Probe)...")
    vlm_metrics, vlm_probs, X_tr_clip, X_va_clip = run_vlm_suite(
        train_paths, y_train, val_paths, y_val, class_names
    )
    all_metrics.update(vlm_metrics)
    all_probs.update(vlm_probs)

    print("\n[5/7] Modern CNN Baseline (ResNet-50 Linear Probe)...")
    m, p, X_tr_res, X_va_res = run_timm_probe(
        train_paths, y_train, val_paths, y_val, class_names, model_name="resnet50"
    )
    all_metrics["resnet50_probe"] = m
    all_probs["resnet50_probe"] = p

    print("\n[6/7] Modern Vision Transformer Baseline (ViT-Tiny/16 Linear Probe)...")
    m, p, X_tr_vit, X_va_vit = run_timm_probe(
        train_paths, y_train, val_paths, y_val, class_names, model_name="vit_tiny_patch16_224"
    )
    all_metrics["vit_tiny_probe"] = m
    all_probs["vit_tiny_probe"] = p

    print("\n[7/7] End-to-End Fine-Tuned Vision Transformer (ViT-Tiny/16, 8 epochs)...")
    m, p, ft_history = run_vit_finetune(
        train_paths,
        y_train,
        val_paths,
        y_val,
        class_names,
        model_name="vit_tiny_patch16_224",
        epochs=8,
        batch_size=32,
        lr=1.5e-4,
    )
    all_metrics["vit_tiny_finetuned"] = m
    all_probs["vit_tiny_finetuned"] = p

    print("\n[Bonus] Running Sample-Efficiency Curve...")
    sample_eff = run_sample_efficiency(
        {
            "classical_seg_lr": (X_tr_seg, X_va_seg),
            "vlm_clip_probe": (X_tr_clip, X_va_clip),
            "resnet50_probe": (X_tr_res, X_va_res),
            "vit_tiny_probe": (X_tr_vit, X_va_vit),
        },
        y_train,
        y_val,
        class_names,
    )

    plot_overall_comparison(all_metrics, RESULTS_DIR / "comparison_overall.png")
    plot_per_class_heatmap(all_metrics, class_names, RESULTS_DIR / "per_class_f1.png")
    plot_sample_efficiency(
        sample_eff,
        zs_generic_f1=all_metrics["vlm_clip_generic"]["mean_f1_samples"],
        zs_domain_f1=all_metrics["vlm_clip_domain"]["mean_f1_samples"],
        out_path=RESULTS_DIR / "sample_efficiency.png",
    )
    failure_records = plot_failure_cases(
        val_paths,
        y_val,
        class_names,
        all_probs,
        all_metrics,
        RESULTS_DIR / "failure_cases.png",
    )

    summary = {
        "dataset": "timm/plant-pathology-2021 (Kaggle Plant Pathology 2021 - FGVC8)",
        "train_samples": int(len(train_paths)),
        "val_samples": int(len(val_paths)),
        "class_names": class_names,
        "train_class_counts": {c: int(y_train[:, i].sum()) for i, c in enumerate(class_names)},
        "val_class_counts": {c: int(y_val[:, i].sum()) for i, c in enumerate(class_names)},
        "train_multilabel_fraction": round(float((y_train.sum(axis=1) > 1).mean()), 4),
        "val_multilabel_fraction": round(float((y_val.sum(axis=1) > 1).mean()), 4),
        "results": all_metrics,
        "finetune_history": ft_history,
        "sample_efficiency": sample_eff,
        "failure_cases": failure_records,
    }
    (RESULTS_DIR / "final_metrics.json").write_text(json.dumps(summary, indent=2))

    print("\n================ FINAL BENCHMARK SUMMARY ================")
    header = f"{'Method':<32} | {'Mean F1':>8} | {'Micro F1':>8} | {'Macro F1':>8} | {'ROC-AUC':>8} | {'Time(s)':>7}"
    print(header)
    print("-" * len(header))
    for k in MODEL_ORDER:
        if k not in all_metrics:
            continue
        mm = all_metrics[k]
        print(
            f"{DISPLAY_NAMES[k]:<32} | {mm['mean_f1_samples']:>8.4f} | {mm['micro_f1']:>8.4f} | "
            f"{mm['macro_f1']:>8.4f} | {mm['mean_roc_auc']:>8.4f} | {mm['runtime_sec']:>7.1f}"
        )


if __name__ == "__main__":
    main()
