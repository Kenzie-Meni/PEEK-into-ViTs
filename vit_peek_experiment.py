#!/usr/bin/env python3
"""Evaluate PEEK variance and RVC on a pretrained ViT-B/16."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

# Keep downloaded weights and plotting caches local to this reproducible project.
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".cache" / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ViT_B_16_Weights, vit_b_16


# ImageNet-1k output indices for Imagenette's ten WordNet classes.
IMAGENETTE_TO_IMAGENET = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/imagenette2-160/val"))
    parser.add_argument("--output", type=Path, default=Path("outputs/vit_b16"))
    parser.add_argument("--max-images", type=int, default=300)
    parser.add_argument(
        "--example-index",
        type=int,
        default=None,
        help="Evaluate one exact ImageFolder index (useful for visualization).",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument(
        "--representation",
        choices=("residual", "mlp-gelu", "attention"),
        default="residual",
        help="Intermediate ViT representation on which to compute PEEK.",
    )
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def balanced_indices(dataset: ImageFolder, maximum: int, seed: int) -> list[int]:
    """Select approximately the same number of examples from every class."""
    if maximum <= 0 or maximum >= len(dataset):
        return list(range(len(dataset)))
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {i: [] for i in range(len(dataset.classes))}
    for index, target in enumerate(dataset.targets):
        by_class[target].append(index)
    for indices in by_class.values():
        rng.shuffle(indices)
    selected: list[int] = []
    while len(selected) < maximum:
        added = False
        for class_index in range(len(dataset.classes)):
            if by_class[class_index] and len(selected) < maximum:
                selected.append(by_class[class_index].pop())
                added = True
        if not added:
            break
    rng.shuffle(selected)
    return selected


def peek_from_tokens(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return PEEK maps and spatial variances for [B, 1+N, D] ViT tokens."""
    patch_tokens = tokens[:, 1:, :].float()
    # Match the CNN formulation: shift each feature/embedding dimension over
    # spatial positions so that its minimum activation is positive.
    shifted = patch_tokens - patch_tokens.amin(dim=1, keepdim=True) + 1e-6
    peek = -(shifted * shifted.log()).sum(dim=-1)
    variance = peek.var(dim=1, unbiased=False)
    side = int(round(peek.shape[1] ** 0.5))
    if side * side != peek.shape[1]:
        raise ValueError(f"Patch-token count {peek.shape[1]} is not a square grid")
    return peek.reshape(-1, side, side), variance


class BlockCollector:
    def __init__(self, model: torch.nn.Module, representation: str):
        self.variances: list[torch.Tensor] = []
        self.first_maps: list[np.ndarray] = []
        self.capture_example = False
        if representation == "residual":
            modules = list(model.encoder.layers)
        elif representation == "mlp-gelu":
            modules = [block.mlp[1] for block in model.encoder.layers]
        elif representation == "attention":
            modules = [block.self_attention for block in model.encoder.layers]
        else:
            raise ValueError(f"Unknown representation: {representation}")
        self.handles = [module.register_forward_hook(self._hook) for module in modules]

    def _hook(self, _module, _inputs, output):
        # MultiheadAttention returns (attention_output, attention_weights).
        if isinstance(output, tuple):
            output = output[0]
        maps, variances = peek_from_tokens(output.detach())
        self.variances.append(variances.cpu())
        if self.capture_example:
            self.first_maps.append(maps[0].cpu().numpy())

    def reset(self, capture_example: bool = False) -> None:
        self.variances = []
        self.first_maps = []
        self.capture_example = capture_example

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def plot_rvc_profile(frame: pd.DataFrame, output: Path) -> None:
    blocks = sorted(frame.block.unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for correct, label, color in [(True, "Correct", "#2878B5"), (False, "Incorrect", "#C82423")]:
        subset = frame[frame.correct == correct]
        if subset.empty:
            continue
        grouped = subset.groupby("block").rvc
        mean = grouped.mean().reindex(blocks)
        sem = grouped.sem().fillna(0).reindex(blocks)
        ax.plot(blocks, mean, marker="o", linewidth=2, label=label, color=color)
        ax.fill_between(blocks, mean - sem, mean + sem, color=color, alpha=0.18)
    ax.set(xlabel="Transformer block", ylabel="Mean RVC", xticks=blocks)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_example(image: torch.Tensor, maps: list[np.ndarray], output: Path) -> None:
    selected = [0, 3, 7, 11]
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    display = (image.cpu() * std + mean).permute(1, 2, 0).clamp(0, 1).numpy()
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    axes[0, 0].imshow(display)
    axes[0, 0].set_title("Input")
    axes[1, 0].imshow(display)
    axes[1, 0].set_title("Input")
    for column, block_index in enumerate(selected, start=1):
        heatmap = maps[block_index]
        lo, hi = np.percentile(heatmap, [2, 98])
        axes[0, column].imshow(heatmap, cmap="magma", vmin=lo, vmax=hi)
        axes[0, column].set_title(f"Block {block_index + 1}")
        axes[1, column].imshow(display)
        axes[1, column].imshow(
            heatmap,
            cmap="magma",
            vmin=lo,
            vmax=hi,
            alpha=0.52,
            interpolation="bilinear",
            extent=(0, display.shape[1], display.shape[0], 0),
        )
        axes[1, column].set_title(f"Block {block_index + 1} overlay")
    for axis in axes.flat:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def plot_all_blocks(image: torch.Tensor, maps: list[np.ndarray], output: Path) -> None:
    """Plot selective, above-average PEEK overlays for every transformer block."""
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    display = (image.cpu() * std + mean).permute(1, 2, 0).clamp(0, 1).numpy()
    fig, axes = plt.subplots(3, 5, figsize=(14, 8.3))
    axes = axes.flat
    axes[0].imshow(display)
    axes[0].set_title("Input")
    variances = np.asarray([np.var(heatmap) for heatmap in maps])
    rvc = variances / np.maximum(variances.sum(), 1e-12)
    for block_index, heatmap in enumerate(maps):
        axis = axes[block_index + 1]
        z = (heatmap - heatmap.mean()) / max(float(heatmap.std()), 1e-12)
        # Hide below-average responses rather than tinting the entire image.
        # This makes the spatial concentration visible without obscuring input.
        alpha = np.clip((z - 0.25) / 2.0, 0.0, 0.78)
        axis.imshow(display)
        axis.imshow(
            z,
            cmap="inferno",
            vmin=0.25,
            vmax=2.25,
            alpha=alpha,
            interpolation="bilinear",
            extent=(0, display.shape[1], display.shape[0], 0),
        )
        axis.set_title(f"Block {block_index + 1}  ·  RVC {100*rvc[block_index]:.1f}%")
    for axis in axes:
        axis.axis("off")
    for unused in range(len(maps) + 1, 15):
        axes[unused].set_visible(False)
    fig.suptitle("PEEK across ViT-B/16 transformer blocks", fontsize=16)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_scores(summary: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = np.where(summary.correct, "#2878B5", "#C82423")
    ax.scatter(
        summary.confidence,
        summary.late_rvc,
        c=colors,
        alpha=0.6,
        s=24,
        edgecolors="none",
    )
    ax.set(xlabel="Predicted-class probability", ylabel="Late-block RVC (blocks 9–12)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def score_mistakes(summary: pd.DataFrame, wide_rvc: pd.DataFrame, seed: int) -> dict:
    y = (~summary.correct).astype(int).to_numpy()
    result: dict[str, float | int | None] = {
        "n_images": int(len(summary)),
        "n_mistakes": int(y.sum()),
        "top1_accuracy": float(summary.correct.mean()),
    }
    if len(np.unique(y)) < 2:
        result.update(
            confidence_error_auroc=None,
            late_rvc_error_auroc=None,
            cv_confidence_rvc_error_auroc=None,
            confidence_error_ap=None,
            cv_confidence_rvc_error_ap=None,
        )
        return result

    confidence_error = 1.0 - summary.confidence.to_numpy()
    late_rvc = summary.late_rvc.to_numpy()
    result["confidence_error_auroc"] = float(roc_auc_score(y, confidence_error))
    result["late_rvc_error_auroc"] = float(roc_auc_score(y, late_rvc))
    result["rvc_entropy_error_auroc"] = float(
        roc_auc_score(y, summary.rvc_entropy.to_numpy())
    )
    result["rvc_centroid_error_auroc"] = float(
        roc_auc_score(y, -summary.rvc_centroid.to_numpy())
    )
    result["confidence_error_ap"] = float(average_precision_score(y, confidence_error))

    min_class = int(np.bincount(y).min())
    folds = min(5, min_class)
    if folds < 2:
        result["cv_confidence_rvc_error_auroc"] = None
        result["cv_confidence_rvc_error_ap"] = None
        return result
    features = np.column_stack([summary.confidence.to_numpy(), wide_rvc.to_numpy()])
    estimator = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    confidence_predictions = cross_val_predict(
        estimator,
        summary[["confidence"]].to_numpy(),
        y,
        cv=split,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    result["cv_confidence_error_auroc"] = float(
        roc_auc_score(y, confidence_predictions)
    )
    result["cv_confidence_error_ap"] = float(
        average_precision_score(y, confidence_predictions)
    )
    predictions = cross_val_predict(
        estimator, features, y, cv=split, method="predict_proba", n_jobs=1
    )[:, 1]
    result["cv_confidence_rvc_error_auroc"] = float(roc_auc_score(y, predictions))
    result["cv_confidence_rvc_error_ap"] = float(average_precision_score(y, predictions))

    compact_features = np.column_stack(
        [summary.confidence.to_numpy(), summary.rvc_entropy.to_numpy()]
    )
    compact_predictions = cross_val_predict(
        estimator, compact_features, y, cv=split, method="predict_proba", n_jobs=1
    )[:, 1]
    result["cv_confidence_rvc_entropy_error_auroc"] = float(
        roc_auc_score(y, compact_predictions)
    )
    result["cv_confidence_rvc_entropy_error_ap"] = float(
        average_precision_score(y, compact_predictions)
    )
    return result


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.data.is_dir():
        raise FileNotFoundError(f"Imagenette validation directory not found: {args.data}")

    device = choose_device(args.device)
    weights = ViT_B_16_Weights.DEFAULT
    dataset = ImageFolder(args.data, transform=weights.transforms())
    unknown = set(dataset.classes) - set(IMAGENETTE_TO_IMAGENET)
    if unknown:
        raise ValueError(f"Unexpected Imagenette class directories: {sorted(unknown)}")
    if args.example_index is not None:
        if not 0 <= args.example_index < len(dataset):
            raise ValueError(
                f"--example-index must be between 0 and {len(dataset) - 1}"
            )
        indices = [args.example_index]
    else:
        indices = balanced_indices(dataset, args.max_images, args.seed)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = vit_b_16(weights=weights).to(device).eval()
    collector = BlockCollector(model, args.representation)
    records: list[dict] = []
    summaries: list[dict] = []
    example_image: torch.Tensor | None = None
    example_maps: list[np.ndarray] = []
    offset = 0

    with torch.inference_mode():
        for batch_number, (images, labels) in enumerate(loader):
            collector.reset(capture_example=batch_number == 0)
            logits = model(images.to(device))
            probabilities = logits.softmax(dim=1)
            confidence, prediction = probabilities.max(dim=1)
            target = torch.tensor(
                [IMAGENETTE_TO_IMAGENET[dataset.classes[int(label)]] for label in labels],
                device=device,
            )
            correct = prediction.eq(target)
            variances = torch.stack(collector.variances, dim=1)
            rvc = variances / variances.sum(dim=1, keepdim=True).clamp_min(1e-12)
            rvc_entropy = -(rvc * rvc.clamp_min(1e-12).log()).sum(dim=1)
            block_numbers = torch.arange(1, rvc.shape[1] + 1, dtype=rvc.dtype)
            rvc_centroid = (rvc * block_numbers).sum(dim=1)

            if batch_number == 0:
                example_image = images[0].clone()
                example_maps = collector.first_maps.copy()

            for row in range(images.shape[0]):
                image_id = offset + row
                summaries.append(
                    {
                        "image_id": image_id,
                        "target_imagenet_index": int(target[row]),
                        "predicted_imagenet_index": int(prediction[row]),
                        "confidence": float(confidence[row]),
                        "correct": bool(correct[row]),
                        "late_rvc": float(rvc[row, -4:].sum()),
                        "rvc_entropy": float(rvc_entropy[row]),
                        "rvc_centroid": float(rvc_centroid[row]),
                        "rvc_peak_share": float(rvc[row].max()),
                    }
                )
                for block in range(rvc.shape[1]):
                    records.append(
                        {
                            "image_id": image_id,
                            "block": block + 1,
                            "peek_variance": float(variances[row, block]),
                            "rvc": float(rvc[row, block]),
                            "correct": bool(correct[row]),
                        }
                    )
            offset += images.shape[0]
            print(f"Processed {offset}/{len(indices)} images", flush=True)

    collector.close()
    frame = pd.DataFrame(records)
    summary = pd.DataFrame(summaries)
    wide_rvc = frame.pivot(index="image_id", columns="block", values="rvc").sort_index()
    metrics = score_mistakes(summary, wide_rvc, args.seed)
    metrics["device"] = str(device)
    metrics["model"] = "torchvision ViT-B/16 (ImageNet-1k V1 weights)"
    metrics["representation"] = args.representation

    frame.to_csv(args.output / "per_image_block_rvc.csv", index=False)
    summary.to_csv(args.output / "predictions.csv", index=False)
    with (args.output / "metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)
    plot_rvc_profile(frame, args.output / "rvc_profile_correct_vs_incorrect.png")
    plot_prediction_scores(summary, args.output / "confidence_vs_late_rvc.png")
    if example_image is not None and len(example_maps) == 12:
        plot_example(example_image, example_maps, args.output / "example_peek_maps.png")
        plot_all_blocks(
            example_image,
            example_maps,
            args.output / "example_peek_all_blocks.png",
        )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
