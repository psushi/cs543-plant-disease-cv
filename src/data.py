"""Dataset loader & local subset builder for Kaggle Plant Pathology 2021 (FGVC8).

Streams from Hugging Face `timm/plant-pathology-2021` so experiments are fast,
reproducible, and zero-auth, while preserving the exact competition labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from src.metrics import DEFAULT_CLASS_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "plant_pathology_2021_subset"
RESULTS_DIR = PROJECT_ROOT / "results"


def _extract_class_names(ds) -> List[str]:
    """Read official class names from HF dataset features if available."""
    features = getattr(ds, "features", None)
    if features:
        for key in ("labels", "label"):
            if key in features:
                feat = features[key]
                inner = getattr(feat, "feature", feat)
                names = getattr(inner, "names", None)
                if names:
                    return list(names)
    return list(DEFAULT_CLASS_NAMES)


def _extract_label_indices(row: dict, class_names: List[str]) -> List[int]:
    """Normalize row labels to a sorted list of integer class indices."""
    raw = row.get("labels", row.get("label"))
    if raw is None:
        raise ValueError(f"Could not find label column in row keys: {list(row.keys())}")
    if isinstance(raw, (int, np.integer)):
        return [int(raw)]
    if isinstance(raw, str):
        return [class_names.index(tok) for tok in raw.split() if tok in class_names]
    return sorted({int(x) for x in raw})


def _save_resized(img: Image.Image, path: Path, max_side: int = 384) -> None:
    img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    img.save(path, format="JPEG", quality=92)


def build_subset(
    train_size: int = 1000,
    val_size: int = 400,
    max_side: int = 384,
    seed: int = 42,
    out_dir: Path = DATA_DIR,
) -> Dict[str, object]:
    """Stream and cache a reproducible local train/val subset from timm/plant-pathology-2021.

    Supports resuming if an existing manifest with fewer samples is already present.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    existing_records: Dict[str, List[dict]] = {"train": [], "validation": []}
    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text())
        existing_records["train"] = prev.get("splits", {}).get("train", [])
        existing_records["validation"] = prev.get("splits", {}).get("validation", [])

    records: Dict[str, List[dict]] = {"train": [], "validation": []}
    class_names: List[str] = list(DEFAULT_CLASS_NAMES)

    split_targets = [("train", train_size), ("validation", val_size)]
    for split_name, target_n in split_targets:
        split_img_dir = out_dir / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)

        prev_items = existing_records[split_name]
        if len(prev_items) >= target_n and all((out_dir / it["path"]).exists() for it in prev_items[:target_n]):
            records[split_name] = prev_items[:target_n]
            print(f"Reusing {target_n} cached {split_name} images from {out_dir}")
            continue

        ds = load_dataset(
            "timm/plant-pathology-2021",
            split=split_name,
            streaming=True,
        )
        class_names = _extract_class_names(ds)

        for idx, row in enumerate(
            tqdm(ds, total=target_n, desc=f"Streaming {split_name}")
        ):
            if idx >= target_n:
                break
            rel_path = f"{split_name}/{split_name}_{idx:05d}.jpg"
            img_path = out_dir / rel_path
            label_ids = _extract_label_indices(row, class_names)
            if not img_path.exists():
                _save_resized(row["image"], img_path, max_side=max_side)
            records[split_name].append(
                {
                    "id": f"{split_name}_{idx:05d}",
                    "path": rel_path,
                    "labels": label_ids,
                    "label_names": [class_names[i] for i in label_ids],
                }
            )

    manifest = {
        "dataset": "timm/plant-pathology-2021",
        "kaggle_competition": "plant-pathology-2021-fgvc8",
        "seed": seed,
        "max_side": max_side,
        "class_names": class_names,
        "train_count": len(records["train"]),
        "val_count": len(records["validation"]),
        "splits": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Saved manifest to {manifest_path} "
        f"(train={manifest['train_count']}, val={manifest['val_count']})"
    )
    return manifest


def load_local_subset(
    data_dir: Path = DATA_DIR,
) -> Tuple[List[str], List[Path], np.ndarray, List[Path], np.ndarray]:
    """Load cached subset paths and binary multi-label matrices (N, C)."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run `python -m src.data` first."
        )
    manifest = json.loads(manifest_path.read_text())
    class_names: List[str] = manifest["class_names"]
    n_classes = len(class_names)

    def _parse(items: List[dict]) -> Tuple[List[Path], np.ndarray]:
        paths = [data_dir / item["path"] for item in items]
        y = np.zeros((len(items), n_classes), dtype=np.int32)
        for row_idx, item in enumerate(items):
            for c in item["labels"]:
                y[row_idx, c] = 1
        return paths, y

    train_paths, y_train = _parse(manifest["splits"]["train"])
    val_paths, y_val = _parse(manifest["splits"]["validation"])
    return class_names, train_paths, y_train, val_paths, y_val


def plot_dataset_overview(
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
) -> Path:
    """Create a 2x3 sample image grid (one representative per class) + label distribution chart."""
    results_dir.mkdir(parents=True, exist_ok=True)
    class_names, train_paths, y_train, val_paths, y_val = load_local_subset(data_dir)

    # 1. Sample grid (one image per class from validation set)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for idx, cls_name in enumerate(class_names):
        ax = axes[idx // 3, idx % 3]
        candidates = np.where(y_val[:, idx] == 1)[0]
        if len(candidates) > 0:
            # Prefer single-label example when available for clarity
            single = [i for i in candidates if y_val[i].sum() == 1]
            chosen = single[0] if single else candidates[0]
            img = Image.open(val_paths[chosen]).convert("RGB")
            ax.imshow(img)
            active = [class_names[c] for c in np.where(y_val[chosen] == 1)[0]]
            ax.set_title(cls_name.replace("_", " ").title(), fontsize=11, fontweight="bold")
        else:
            ax.text(0.5, 0.5, "No sample", ha="center", va="center")
            ax.set_title(cls_name)
        ax.axis("off")

    fig.suptitle(
        "Kaggle Plant Pathology 2021 (FGVC8): Representative Validation Examples",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    grid_path = results_dir / "sample_grid.png"
    fig.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Class distribution bar chart
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(class_names))
    w = 0.36
    train_counts = y_train.sum(axis=0)
    val_counts = y_val.sum(axis=0)
    ax.bar(x - w / 2, train_counts, width=w, label=f"Train (n={len(y_train)})", color="#2b6cb0")
    ax.bar(x + w / 2, val_counts, width=w, label=f"Validation (n={len(y_val)})", color="#ed8936")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_ylabel("Positive Image Count")
    ax.set_title("Kaggle Plant Pathology 2021: Multi-Label Class Distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i in range(len(class_names)):
        ax.text(x[i] - w / 2, train_counts[i] + 3, str(int(train_counts[i])), ha="center", fontsize=8)
        ax.text(x[i] + w / 2, val_counts[i] + 3, str(int(val_counts[i])), ha="center", fontsize=8)
    plt.tight_layout()
    dist_path = results_dir / "class_distribution.png"
    fig.savefig(dist_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return grid_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local Plant Pathology 2021 subset")
    parser.add_argument("--train-size", type=int, default=600)
    parser.add_argument("--val-size", type=int, default=300)
    parser.add_argument("--max-side", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    build_subset(
        train_size=args.train_size,
        val_size=args.val_size,
        max_side=args.max_side,
        seed=args.seed,
    )
    plot_dataset_overview()


if __name__ == "__main__":
    main()
