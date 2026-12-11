"""Classical Computer Vision baselines: Global vs. ExG Leaf-Segmented descriptors.

Implements:
1. Global HSV + CIELAB color histograms + center stats + uniform LBP + HOG.
2. Intermediate classical foreground leaf segmentation using the Excess-Green (ExG)
   vegetation index (Woebbecke et al., 1995), Otsu thresholding, morphological closing,
   and binary hole filling (preserving interior lesions), followed by masked color,
   explicit pathology chromaticity ratios, masked LBP, and masked HOG.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2hsv, rgb2lab
from skimage.feature import hog, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk, opening
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.metrics import evaluate_multilabel, tune_thresholds_oof


def compute_leaf_mask(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Excess-Green (ExG) map and filled binary foreground leaf mask.

    Args:
        rgb: Float32 RGB image in [0, 1] of shape (H, W, 3).

    Returns:
        exg: Normalized Excess-Green map (H, W).
        mask: Boolean foreground leaf mask (H, W).
    """
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    denom = r + g + b + 1e-6
    exg = (2.0 * g - r - b) / denom

    # Otsu threshold on ExG to separate green foliage from soil/bark/sky
    try:
        thresh = max(float(threshold_otsu(exg)), 0.02)
    except ValueError:
        thresh = 0.05

    raw_mask = exg >= thresh
    # Clean noise and fill interior holes so brown/orange/white lesions inside leaves remain foreground
    cleaned = opening(raw_mask, disk(3))
    cleaned = closing(cleaned, disk(7))
    filled = ndimage.binary_fill_holes(cleaned)

    # Keep connected components >= 4% of image area
    labeled, n_comp = ndimage.label(filled)
    min_pixels = int(0.04 * rgb.shape[0] * rgb.shape[1])
    mask = np.zeros_like(filled, dtype=bool)
    if n_comp > 0:
        sizes = ndimage.sum(filled, labeled, range(1, n_comp + 1))
        for comp_id, sz in enumerate(sizes, start=1):
            if sz >= min_pixels:
                mask |= labeled == comp_id

    # Graceful fallback for heavily bleached/necrotic leaves (e.g., severe powdery mildew)
    if mask.mean() < 0.12:
        h, w = rgb.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        mask = ((yy - cy) / (0.42 * h)) ** 2 + ((xx - cx) / (0.42 * w)) ** 2 <= 1.0

    return exg.astype(np.float32), mask


def extract_classical_features(img_path: Path, size: int = 192, segmented: bool = False) -> np.ndarray:
    """Extract hand-crafted color, texture (LBP), and shape (HOG) descriptors."""
    img = Image.open(img_path).convert("RGB").resize((size, size), Image.BICUBIC)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    hsv = rgb2hsv(rgb)
    lab = rgb2lab(rgb)
    lab_ranges = [(0.0, 100.0), (-100.0, 100.0), (-100.0, 100.0)]

    gray = 0.2989 * rgb[:, :, 0] + 0.5870 * rgb[:, :, 1] + 0.1140 * rgb[:, :, 2]
    gray_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    lbp = local_binary_pattern(gray_u8, P=16, R=2, method="uniform")

    if not segmented:
        hsv_hists = [
            np.histogram(hsv[:, :, c], bins=16, range=(0.0, 1.0), density=True)[0]
            for c in range(3)
        ]
        lab_hists = [
            np.histogram(lab[:, :, c], bins=16, range=lab_ranges[c], density=True)[0]
            for c in range(3)
        ]
        m = int(size * 0.2)
        hsv_c = hsv[m : size - m, m : size - m]
        lab_c = lab[m : size - m, m : size - m]
        center_stats = np.concatenate(
            [
                hsv_c.mean(axis=(0, 1)),
                hsv_c.std(axis=(0, 1)),
                lab_c.mean(axis=(0, 1)) / 100.0,
                lab_c.std(axis=(0, 1)) / 100.0,
            ]
        )
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=18, range=(0, 18), density=True)
        gray_128 = np.asarray(img.convert("L").resize((128, 128), Image.BICUBIC), dtype=np.float32) / 255.0
        hog_feat = hog(
            gray_128,
            orientations=8,
            pixels_per_cell=(32, 32),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        return np.concatenate(hsv_hists + lab_hists + [center_stats, lbp_hist, hog_feat]).astype(
            np.float32
        )

    # Segmented foreground pipeline
    exg, mask = compute_leaf_mask(rgb)
    fg_hsv = hsv[mask]
    fg_lab = lab[mask]
    fg_exg = exg[mask]
    fg_lbp = lbp[mask]

    hsv_hists = [
        np.histogram(fg_hsv[:, c], bins=16, range=(0.0, 1.0), density=True)[0]
        for c in range(3)
    ]
    lab_hists = [
        np.histogram(fg_lab[:, c], bins=16, range=lab_ranges[c], density=True)[0]
        for c in range(3)
    ]

    # Explicit plant-pathology chromaticity & lesion ratios over leaf foreground
    chroma = np.sqrt(fg_lab[:, 1] ** 2 + fg_lab[:, 2] ** 2)
    rust_orange_ratio = float(
        np.mean((fg_hsv[:, 0] >= 0.04) & (fg_hsv[:, 0] <= 0.16) & (fg_hsv[:, 1] >= 0.40))
    )
    mildew_white_ratio = float(np.mean((fg_lab[:, 0] >= 62.0) & (chroma <= 18.0)))
    scab_dark_ratio = float(np.mean((fg_lab[:, 0] <= 36.0) & (fg_exg < 0.08)))
    brown_spot_ratio = float(np.mean((fg_lab[:, 1] > 2.0) & (fg_lab[:, 2] > 6.0)))
    healthy_green_ratio = float(np.mean(fg_exg >= 0.12))
    fg_area_frac = float(mask.mean())

    domain_stats = np.concatenate(
        [
            np.array(
                [
                    fg_area_frac,
                    rust_orange_ratio,
                    mildew_white_ratio,
                    scab_dark_ratio,
                    brown_spot_ratio,
                    healthy_green_ratio,
                ],
                dtype=np.float32,
            ),
            fg_hsv.mean(axis=0),
            fg_hsv.std(axis=0),
            fg_lab.mean(axis=0) / 100.0,
            fg_lab.std(axis=0) / 100.0,
        ]
    )

    lbp_hist, _ = np.histogram(fg_lbp, bins=18, range=(0, 18), density=True)

    # Zero out background before computing HOG gradients
    masked_rgb = (rgb * mask[:, :, None] * 255.0).astype(np.uint8)
    gray_128 = (
        np.asarray(
            Image.fromarray(masked_rgb).convert("L").resize((128, 128), Image.BICUBIC),
            dtype=np.float32,
        )
        / 255.0
    )
    hog_feat = hog(
        gray_128,
        orientations=8,
        pixels_per_cell=(32, 32),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    return np.concatenate(hsv_hists + lab_hists + [domain_stats, lbp_hist, hog_feat]).astype(
        np.float32
    )


def extract_classical_matrix(
    paths: Sequence[Path], segmented: bool = False, desc: str = "Classical CV features"
) -> np.ndarray:
    feats = [extract_classical_features(p, segmented=segmented) for p in tqdm(paths, desc=desc)]
    return np.vstack(feats)


def fit_eval_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_names: Sequence[str],
    C: float = 0.2,
    classifier_type: str = "logreg",
    seed: int = 42,
) -> Tuple[Dict[str, object], np.ndarray]:
    """Fit OOF-calibrated multi-label classical/linear head and evaluate on validation."""
    def make_clf() -> Pipeline:
        if classifier_type == "rf":
            return Pipeline(
                [
                    (
                        "clf",
                        OneVsRestClassifier(
                            RandomForestClassifier(
                                n_estimators=200,
                                max_depth=14,
                                class_weight="balanced_subsample",
                                n_jobs=-1,
                                random_state=seed,
                            )
                        ),
                    )
                ]
            )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    OneVsRestClassifier(
                        LogisticRegression(
                            C=C,
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        )
                    ),
                ),
            ]
        )

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof_prob = np.zeros_like(y_train, dtype=np.float64)
    for tr_idx, va_idx in kf.split(X_train):
        fold_clf = make_clf()
        fold_clf.fit(X_train[tr_idx], y_train[tr_idx])
        oof_prob[va_idx] = fold_clf.predict_proba(X_train[va_idx])

    thresholds = tune_thresholds_oof(y_train, oof_prob)

    final_clf = make_clf()
    final_clf.fit(X_train, y_train)
    val_prob = final_clf.predict_proba(X_val)

    metrics = evaluate_multilabel(
        y_true=y_val,
        y_prob=val_prob,
        class_names=class_names,
        thresholds=thresholds,
    )
    metrics["feature_dim"] = int(X_train.shape[1])
    metrics["thresholds"] = [round(float(t), 3) for t in thresholds]
    return metrics, val_prob


def run_classical_baseline(
    train_paths: Sequence[Path],
    y_train: np.ndarray,
    val_paths: Sequence[Path],
    y_val: np.ndarray,
    class_names: Sequence[str],
    segmented: bool = False,
    classifier_type: str = "logreg",
    seed: int = 42,
    precomputed: Tuple[np.ndarray, np.ndarray] | None = None,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    """Train & evaluate classical CV multi-label classifier with OOF threshold tuning."""
    t0 = time.perf_counter()
    if precomputed is not None:
        X_train, X_val = precomputed
    else:
        tag = "Classical Segmented" if segmented else "Classical Global"
        X_train = extract_classical_matrix(train_paths, segmented=segmented, desc=f"{tag} (train)")
        X_val = extract_classical_matrix(val_paths, segmented=segmented, desc=f"{tag} (val)")

    metrics, val_prob = fit_eval_linear_probe(
        X_train,
        y_train,
        X_val,
        y_val,
        class_names=class_names,
        C=0.2,
        classifier_type=classifier_type,
        seed=seed,
    )
    metrics["segmented"] = segmented
    metrics["classifier"] = classifier_type
    metrics["runtime_sec"] = round(time.perf_counter() - t0, 2)
    return metrics, val_prob, X_train, X_val


def save_classical_stage_figure(
    val_paths: Sequence[Path],
    y_val: np.ndarray,
    class_names: Sequence[str],
    out_path: Path,
) -> None:
    """Illustrate intermediate classical leaf segmentation stages on 4 diverse disease classes."""
    target_classes = ["healthy", "rust", "powdery_mildew", "scab"]
    chosen_indices: List[Tuple[str, int]] = []
    for cls_name in target_classes:
        if cls_name not in class_names:
            continue
        c_idx = class_names.index(cls_name)
        cands = np.where((y_val[:, c_idx] == 1) & (y_val.sum(axis=1) == 1))[0]
        if len(cands) == 0:
            cands = np.where(y_val[:, c_idx] == 1)[0]
        if len(cands) > 0:
            chosen_indices.append((cls_name, int(cands[0])))

    fig, axes = plt.subplots(len(chosen_indices), 4, figsize=(12.5, 2.7 * len(chosen_indices)))
    col_titles = [
        "1. Original Orchard Image",
        "2. Excess-Green (ExG) Map",
        "3. Filled Leaf Mask (Otsu)",
        "4. Masked Leaf Foreground",
    ]
    for r, (cls_name, idx) in enumerate(chosen_indices):
        img = Image.open(val_paths[idx]).convert("RGB").resize((256, 256), Image.BICUBIC)
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        exg, mask = compute_leaf_mask(rgb)
        masked_rgb = rgb * mask[:, :, None]

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(cls_name.replace("_", " ").title(), fontsize=10, fontweight="bold")
        axes[r, 1].imshow(exg, cmap="RdYlGn", vmin=-0.25, vmax=0.35)
        axes[r, 2].imshow(mask, cmap="gray")
        axes[r, 3].imshow(masked_rgb)

        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Classical CV Intermediate Stages: Excess-Green Foreground Leaf Segmentation",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
