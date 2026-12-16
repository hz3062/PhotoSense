"""Plot numerical diagnostics from an existing training run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from resources import ROOT


def plot(folder):
    metrics = json.loads((folder / "metrics.json").read_text())
    with (folder / "history.csv").open() as f:
        history = list(csv.DictReader(f))
    with (folder / "rating_test.csv").open() as f:
        ratings = list(csv.DictReader(f))
    colors = ["#ae551b", "#14614b"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
    for k, name in enumerate(["statistics", "fusion"]):
        data = [r for r in history if r["model"] == name]
        for split, ls in [("train", "--"), ("val", "-")]:
            axes[0].plot(
                [int(r["epoch"]) for r in data],
                [float(r[split + "_weighted_mse"]) for r in data],
                ls=ls,
                color=colors[k],
                label=name + " " + split,
            )
        values = metrics[name]["per_defect_positive_mae"]
        axes[1].barh(
            [i + 0.36 * k for i in range(6)],
            list(values.values()),
            height=0.34,
            color=colors[k],
            label=name,
        )
    axes[0].legend(frameon=False)
    axes[0].set(
        title="Learning curves",
        xlabel="Epoch",
        ylabel="Weighted mean squared error",
        yscale="log",
    )
    axes[1].set_yticks([i + 0.18 for i in range(6)], list(values))
    axes[1].set(
        title="Severity error on injected defects",
        xlabel="Mean absolute error on a 0–1 scale",
    )
    axes[1].legend(frameon=False, loc="lower right")
    axes[2].scatter(
        [float(r["human_rating"]) for r in ratings],
        [float(r["combined"]) for r in ratings],
        s=19,
        color=colors[1],
        alpha=0.52,
        edgecolors="none",
    )
    axes[2].axhline(75, color=colors[0], lw=1.3, ls="--", label="Default cutoff")
    axes[2].set(
        title=f"KonIQ sample ({len(ratings)} photos)",
        xlabel="Mean human rating (1–5)",
        ylabel="PhotoSense score (0–100)",
    )
    axes[2].legend(loc="lower right", frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", alpha=0.16)
    fig.savefig(folder / "diagnostics.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "weights")
    plot(parser.parse_args().folder)
