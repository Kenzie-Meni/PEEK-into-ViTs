#!/usr/bin/env python3
"""Create a matched summary of the three ViT PEEK representation variants."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

import matplotlib.pyplot as plt
import pandas as pd


VARIANTS = {
    "Residual tokens": ROOT / "outputs" / "vit_b16_full",
    "MLP–GELU features": ROOT / "outputs" / "vit_b16_full_mlp_gelu",
    "Attention output": ROOT / "outputs" / "vit_b16_full_attention",
}


def main() -> None:
    output = ROOT / "outputs" / "vit_b16_comparison"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    profiles = {}
    for label, directory in VARIANTS.items():
        with (directory / "metrics.json").open() as handle:
            metrics = json.load(handle)
        rows.append(
            {
                "representation": label,
                "cv_confidence_auroc": metrics["cv_confidence_error_auroc"],
                "cv_confidence_ap": metrics["cv_confidence_error_ap"],
                "cv_confidence_rvc_auroc": metrics["cv_confidence_rvc_error_auroc"],
                "cv_confidence_rvc_ap": metrics["cv_confidence_rvc_error_ap"],
                "rvc_entropy_auroc": metrics["rvc_entropy_error_auroc"],
                "rvc_centroid_auroc": metrics["rvc_centroid_error_auroc"],
            }
        )
        block_data = pd.read_csv(directory / "per_image_block_rvc.csv")
        profiles[label] = block_data.groupby("block").rvc.mean()

    summary = pd.DataFrame(rows)
    summary.to_csv(output / "representation_metrics.csv", index=False)

    colors = ["#2878B5", "#E07A2D", "#4C956C"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for (label, profile), color in zip(profiles.items(), colors):
        axes[0].plot(
            profile.index,
            profile.values,
            marker="o",
            linewidth=2,
            label=label,
            color=color,
        )
    axes[0].set(
        xlabel="Transformer block",
        ylabel="Mean RVC",
        xticks=range(1, 13),
        title="Layer-wise RVC profile",
    )
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=9)

    x = range(len(summary))
    width = 0.34
    axes[1].bar(
        [i - width / 2 for i in x],
        summary.cv_confidence_rvc_auroc,
        width,
        label="AUROC",
        color="#2878B5",
    )
    axes[1].bar(
        [i + width / 2 for i in x],
        summary.cv_confidence_rvc_ap,
        width,
        label="Average precision",
        color="#E07A2D",
    )
    axes[1].axhline(
        summary.cv_confidence_auroc.iloc[0],
        color="#2878B5",
        linestyle="--",
        alpha=0.65,
    )
    axes[1].axhline(
        summary.cv_confidence_ap.iloc[0],
        color="#E07A2D",
        linestyle="--",
        alpha=0.65,
    )
    axes[1].set(
        xticks=list(x),
        xticklabels=["Residual", "MLP–GELU", "Attention"],
        ylabel="Cross-validated score",
        title="Confidence + 12-dimensional RVC",
        ylim=(0.5, 0.91),
    )
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "representation_comparison.png", dpi=220)
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
