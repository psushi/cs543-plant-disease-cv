"""Modern Vision Backbones (CNN & Vision Transformer): Linear Probes + End-to-End ViT Fine-Tuning."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from src.baseline_classical import fit_eval_linear_probe
from src.metrics import evaluate_multilabel, tune_thresholds_oof


class _ImageListDataset(Dataset):
    def __init__(self, paths: Sequence[Path], transform, labels: np.ndarray | None = None):
        self.paths = list(paths)
        self.transform = transform
        self.labels = labels

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        x = self.transform(img)
        if self.labels is None:
            return x
        return x, torch.tensor(self.labels[idx], dtype=torch.float32)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def extract_timm_embeddings(
    paths: Sequence[Path],
    model_name: str,
    batch_size: int = 32,
    desc: str | None = None,
) -> Tuple[np.ndarray, str]:
    """Extract frozen visual embeddings from any pretrained `timm` backbone."""
    device = get_device()
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    model.eval().to(device)
    data_cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_cfg, is_training=False)

    loader = DataLoader(
        _ImageListDataset(paths, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    chunks = []
    for batch in tqdm(loader, desc=desc or f"{model_name} embeddings"):
        batch = batch.to(device)
        feats = model(batch)
        chunks.append(feats.detach().cpu().numpy())
    return np.vstack(chunks).astype(np.float32), str(device)


def run_timm_probe(
    train_paths: Sequence[Path],
    y_train: np.ndarray,
    val_paths: Sequence[Path],
    y_val: np.ndarray,
    class_names: Sequence[str],
    model_name: str = "vit_tiny_patch16_224",
    C: float = 0.5,
    seed: int = 42,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    """Extract frozen pretrained backbone embeddings and train an OOF-calibrated linear probe."""
    t0 = time.perf_counter()
    X_train, device_str = extract_timm_embeddings(
        train_paths, model_name, desc=f"{model_name} (train)"
    )
    X_val, _ = extract_timm_embeddings(
        val_paths, model_name, desc=f"{model_name} (val)"
    )

    metrics, val_prob = fit_eval_linear_probe(
        X_train,
        y_train,
        X_val,
        y_val,
        class_names=class_names,
        C=C,
        classifier_type="logreg",
        seed=seed,
    )
    metrics["model_name"] = model_name
    metrics["device"] = device_str
    metrics["runtime_sec"] = round(time.perf_counter() - t0, 2)
    return metrics, val_prob, X_train, X_val


def run_vit_finetune(
    train_paths: Sequence[Path],
    y_train: np.ndarray,
    val_paths: Sequence[Path],
    y_val: np.ndarray,
    class_names: Sequence[str],
    model_name: str = "vit_tiny_patch16_224",
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1.5e-4,
    seed: int = 42,
) -> Tuple[Dict[str, object], np.ndarray, List[dict]]:
    """End-to-end fine-tuning of a Vision Transformer with strict internal dev calibration."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    n_classes = len(class_names)
    model = timm.create_model(model_name, pretrained=True, num_classes=n_classes)
    data_cfg = timm.data.resolve_model_data_config(model)
    mean = data_cfg["mean"]
    std = data_cfg["std"]
    img_size = data_cfg["input_size"][1]

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = timm.data.create_transform(**data_cfg, is_training=False)

    # Strict internal 85/15 split inside training data for early stopping & threshold calibration
    indices = np.arange(len(train_paths))
    tr_idx, dev_idx = train_test_split(indices, test_size=0.15, random_state=seed)
    tr_paths = [train_paths[i] for i in tr_idx]
    dev_paths = [train_paths[i] for i in dev_idx]
    y_tr, y_dev = y_train[tr_idx], y_train[dev_idx]

    tr_loader = DataLoader(
        _ImageListDataset(tr_paths, train_tf, y_tr),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    dev_loader = DataLoader(
        _ImageListDataset(dev_paths, eval_tf, y_dev),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        _ImageListDataset(val_paths, eval_tf),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Mild positive class weighting computed strictly from internal training split
    pos_counts = np.clip(y_tr.sum(axis=0), 1.0, None)
    neg_counts = np.clip(len(y_tr) - pos_counts, 1.0, None)
    pos_weight = np.clip(np.sqrt(neg_counts / pos_counts), 1.0, 4.0)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
    )

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    @torch.no_grad()
    def _predict_probs(loader) -> np.ndarray:
        model.eval()
        out = []
        for batch in loader:
            xb = batch[0] if isinstance(batch, (list, tuple)) else batch
            logits = model(xb.to(device))
            out.append(torch.sigmoid(logits).detach().cpu().numpy())
        return np.vstack(out)

    best_dev_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_dev_probs = None
    history: List[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        dev_probs = _predict_probs(dev_loader)
        dev_metrics = evaluate_multilabel(y_dev, dev_probs, class_names=class_names)
        avg_loss = running_loss / max(n_batches, 1)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "dev_mean_f1": dev_metrics["mean_f1_samples"],
                "dev_auc": dev_metrics["mean_roc_auc"],
            }
        )
        print(
            f"  [Fine-Tune {model_name}] Epoch {epoch}/{epochs} | "
            f"loss={avg_loss:.4f} | dev_F1={dev_metrics['mean_f1_samples']:.4f} | "
            f"dev_AUC={dev_metrics['mean_roc_auc']:.4f}"
        )
        if dev_metrics["mean_roc_auc"] > best_dev_auc:
            best_dev_auc = float(dev_metrics["mean_roc_auc"])
            best_state = copy.deepcopy(model.state_dict())
            best_dev_probs = dev_probs

    model.load_state_dict(best_state)
    thresholds = tune_thresholds_oof(y_dev, best_dev_probs)
    val_prob = _predict_probs(val_loader)

    metrics = evaluate_multilabel(
        y_true=y_val,
        y_prob=val_prob,
        class_names=class_names,
        thresholds=thresholds,
    )
    metrics["model_name"] = f"{model_name} (end-to-end fine-tuned, {epochs} epochs)"
    metrics["device"] = str(device)
    metrics["thresholds"] = [round(float(t), 3) for t in thresholds]
    metrics["runtime_sec"] = round(time.perf_counter() - t0, 2)
    return metrics, val_prob, history


# Backwards-compatible alias for earlier scripts
run_vit_baseline = run_timm_probe
