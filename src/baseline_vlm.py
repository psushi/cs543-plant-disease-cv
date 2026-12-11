"""Vision-Language Model (OpenCLIP) baselines: Zero-Shot Generic, Domain Prompts, and Linear Probe."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import open_clip
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.baseline_classical import fit_eval_linear_probe
from src.metrics import evaluate_multilabel


GENERIC_PROMPTS: Dict[str, List[str]] = {
    "complex": [
        "a photo of an apple leaf with complex plant disease",
        "an apple leaf with multiple diseases",
    ],
    "frog_eye_leaf_spot": [
        "a photo of an apple leaf with frog eye leaf spot",
        "an apple leaf infected with frog eye leaf spot",
    ],
    "healthy": [
        "a photo of a healthy apple leaf",
        "a healthy green apple tree leaf",
    ],
    "powdery_mildew": [
        "a photo of an apple leaf with powdery mildew",
        "an apple leaf infected with powdery mildew",
    ],
    "rust": [
        "a photo of an apple leaf with cedar apple rust",
        "an apple leaf infected with rust",
    ],
    "scab": [
        "a photo of an apple leaf with apple scab",
        "an apple leaf infected with scab",
    ],
}

DOMAIN_SYMPTOM_PROMPTS: Dict[str, List[str]] = {
    "complex": [
        "a severely damaged apple leaf showing multiple overlapping fungal diseases, spots, and necrosis",
        "an orchard apple leaf affected by complex mixed plant pathology symptoms and heavy lesions",
    ],
    "frog_eye_leaf_spot": [
        "an apple leaf with small circular tan-brown necrotic frog-eye leaf spots bordered by dark purple rings",
        "apple foliage showing brown circular lesions with lighter tan centers known as frog-eye leaf spot",
    ],
    "healthy": [
        "a clean, vibrant healthy green apple tree leaf with smooth foliage and no disease spots or lesions",
        "an unblemished healthy apple leaf in an orchard free of fungal spots, rust, or powdery coating",
    ],
    "powdery_mildew": [
        "an apple leaf coated in white to pale gray powdery fungal mildew growth causing curled foliage",
        "apple tree leaves covered with dusty white powdery mildew patches on the leaf surface",
    ],
    "rust": [
        "an apple leaf covered in bright orange and yellow cedar apple rust spots and pustules",
        "apple foliage with vivid orange-yellow circular rust lesions caused by cedar apple rust fungus",
    ],
    "scab": [
        "an apple leaf with dark olive-brown to black velvety blotches and irregular apple scab lesions",
        "apple foliage showing dark smudgy scabby lesions and distorted tissue from apple scab fungus",
    ],
}


class _ImageListDataset(Dataset):
    def __init__(self, paths: Sequence[Path], preprocess):
        self.paths = list(paths)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.preprocess(img)


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def _encode_images(
    model, preprocess, paths: Sequence[Path], device: torch.device, desc: str
) -> torch.Tensor:
    loader = DataLoader(
        _ImageListDataset(paths, preprocess),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    chunks = []
    for batch in tqdm(loader, desc=desc):
        batch = batch.to(device)
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        chunks.append(feats)
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _encode_prompts(
    model,
    tokenizer,
    class_names: Sequence[str],
    prompt_map: Dict[str, List[str]],
    device: torch.device,
) -> torch.Tensor:
    class_embeddings = []
    for cls_name in class_names:
        prompts = prompt_map[cls_name]
        tokens = tokenizer(prompts).to(device)
        txt = model.encode_text(tokens)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        mean_emb = txt.mean(dim=0)
        mean_emb = mean_emb / mean_emb.norm()
        class_embeddings.append(mean_emb)
    return torch.stack(class_embeddings, dim=0)


def run_vlm_suite(
    train_paths: Sequence[Path],
    y_train: np.ndarray,
    val_paths: Sequence[Path],
    y_val: np.ndarray,
    class_names: Sequence[str],
    model_name: str = "ViT-B-32",
    pretrained: str = "laion2b_s34b_b79k",
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Run Zero-Shot Generic, Zero-Shot Domain Prompts, and Linear-Probed OpenCLIP."""
    t0 = time.perf_counter()
    device = _get_device()

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval().to(device)

    val_feats = _encode_images(model, preprocess, val_paths, device, desc=f"CLIP {model_name} (val)")
    val_encode_time = time.perf_counter() - t0
    logit_scale = model.logit_scale.exp().clamp(max=100.0)

    results: Dict[str, Dict[str, object]] = {}
    probs_out: Dict[str, np.ndarray] = {}

    for label, prompt_map in [
        ("vlm_clip_generic", GENERIC_PROMPTS),
        ("vlm_clip_domain", DOMAIN_SYMPTOM_PROMPTS),
    ]:
        t1 = time.perf_counter()
        text_features = _encode_prompts(model, tokenizer, class_names, prompt_map, device)
        logits = logit_scale * (val_feats @ text_features.T)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        # Strict zero-shot decision rule (no peeking at validation labels):
        # predict classes with softmax prob >= 0.28, always ensuring top-1.
        metrics = evaluate_multilabel(
            y_true=y_val,
            y_prob=probs,
            class_names=class_names,
            thresholds=np.full(len(class_names), 0.28),
        )
        metrics["model_name"] = f"OpenCLIP {model_name} ({pretrained})"
        metrics["prompt_style"] = label
        metrics["device"] = str(device)
        metrics["zero_shot_threshold"] = 0.28
        metrics["runtime_sec"] = round(val_encode_time + (time.perf_counter() - t1), 2)
        results[label] = metrics
        probs_out[label] = probs

    # Now encode train images to evaluate CLIP image-encoder linear adaptation
    t2 = time.perf_counter()
    train_feats = _encode_images(
        model, preprocess, train_paths, device, desc=f"CLIP {model_name} (train)"
    )
    X_train_clip = train_feats.detach().cpu().numpy().astype(np.float32)
    X_val_clip = val_feats.detach().cpu().numpy().astype(np.float32)

    probe_metrics, probe_probs = fit_eval_linear_probe(
        X_train_clip,
        y_train,
        X_val_clip,
        y_val,
        class_names=class_names,
        C=0.5,
        classifier_type="logreg",
        seed=seed,
    )
    probe_metrics["model_name"] = f"OpenCLIP {model_name} Linear Probe"
    probe_metrics["device"] = str(device)
    probe_metrics["runtime_sec"] = round(val_encode_time + (time.perf_counter() - t2), 2)
    results["vlm_clip_probe"] = probe_metrics
    probs_out["vlm_clip_probe"] = probe_probs

    return results, probs_out, X_train_clip, X_val_clip
