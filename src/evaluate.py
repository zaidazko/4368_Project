"""Task 3 - Compare Naive Bayes, SVM, and Logistic Regression.

Reads the saved test metrics for each model and writes:
  artifacts/model_comparison.csv
  artifacts/charts/metric_comparison.png
  artifacts/charts/confusion_matrices.png
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.features import ARTIFACTS_DIR
from src.preprocess import PROJECT_ROOT

CHARTS_DIR = ARTIFACTS_DIR / "charts"
COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"
METRIC_CHART_PATH = CHARTS_DIR / "metric_comparison.png"
CM_CHART_PATH = CHARTS_DIR / "confusion_matrices.png"

# Model name -> metrics file. Order here is the order in every chart and table.
MODELS = {
    "Naive Bayes": "metrics_nb.json",
    "SVM": "metrics_svm.json",
    "Logistic Regression": "metrics_lr.json",
}
METRICS = ["accuracy", "precision", "recall", "f1"]
METRIC_LABELS = ["Accuracy", "Precision", "Recall", "F1"]

# One fixed color per model (colorblind-checked).
COLORS = {
    "Naive Bayes": "#2a78d6",
    "SVM": "#eb6834",
    "Logistic Regression": "#1baf7a",
}
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def load_all_metrics() -> dict[str, dict]:
    results = {}
    for name, filename in MODELS.items():
        path = ARTIFACTS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {filename}. Train the {name} model first."
            )
        results[name] = json.loads(path.read_text(encoding="utf-8"))
    return results


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, m in results.items():
        (tn, fp), (fn, tp) = m["confusion_matrix"]
        rows.append({
            "model": name,
            **{k: round(m[k], 4) for k in METRICS},
            "ham_flagged_as_spam": fp,
            "spam_missed": fn,
        })
    return pd.DataFrame(rows)


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_metric_comparison(results: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5), facecolor=SURFACE)
    style_axes(ax)

    n_models = len(results)
    group_width = 0.8
    bar_width = group_width / n_models
    x = np.arange(len(METRICS))

    for i, (name, m) in enumerate(results.items()):
        values = [m[k] for k in METRICS]
        offset = (i - (n_models - 1) / 2) * bar_width
        bars = ax.bar(
            x + offset, values, bar_width * 0.92,  # small gap between bars
            color=COLORS[name], label=name, zorder=2,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, value + 0.003,
                f"{value:.3f}", ha="center", va="bottom",
                fontsize=8.5, color=TEXT,
            )

    # Zoomed y-axis so small differences are visible (noted in the title).
    ax.set_ylim(0.8, 1.02)
    ax.set_xticks(x, METRIC_LABELS, fontsize=11, color=TEXT)
    ax.set_ylabel("Score on test set (y-axis starts at 0.80)", color=TEXT_MUTED)
    ax.set_title(
        "Model comparison on the test set (spam = positive class)",
        loc="left", fontsize=13, color=TEXT, pad=14,
    )
    ax.legend(
        frameon=False, ncol=n_models, loc="upper left",
        bbox_to_anchor=(0, -0.08), labelcolor=TEXT,
    )
    fig.tight_layout()
    fig.savefig(METRIC_CHART_PATH, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion_matrices(results: dict[str, dict]) -> None:
    # Single-hue light->dark blue scale for counts.
    cmap = LinearSegmentedColormap.from_list("blues", ["#eef4fc", "#2a78d6", "#104281"])
    labels = ["Ham", "Spam"]

    fig, axes = plt.subplots(
        1, len(results), figsize=(4.2 * len(results), 4.4), facecolor=SURFACE
    )
    for ax, (name, m) in zip(axes, results.items()):
        cm = np.array(m["confusion_matrix"])
        # Log scale so the small error counts still get some color next to ~500.
        ax.imshow(np.log1p(cm), cmap=cmap, vmin=0, vmax=np.log1p(cm.max()))
        for (r, c), count in np.ndenumerate(cm):
            dark = np.log1p(count) > 0.55 * np.log1p(cm.max())
            ax.text(
                c, r, str(count), ha="center", va="center", fontsize=16,
                color="white" if dark else TEXT, fontweight="bold",
            )
        ax.set_xticks([0, 1], labels, color=TEXT)
        ax.set_yticks([0, 1], labels, color=TEXT)
        ax.set_xlabel("Predicted", color=TEXT_MUTED)
        ax.set_ylabel("Actual", color=TEXT_MUTED)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(name, color=TEXT, fontsize=12, pad=10)

    fig.suptitle(
        "Confusion matrices on the test set (600 emails)",
        x=0.01, ha="left", fontsize=13, color=TEXT,
    )
    fig.tight_layout()
    fig.savefig(CM_CHART_PATH, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def run() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    results = load_all_metrics()

    table = comparison_table(results)
    table.to_csv(COMPARISON_PATH, index=False)
    print("Model comparison (test set, spam = positive class):")
    print(table.to_string(index=False))

    best = table.loc[table["f1"].idxmax(), "model"]
    print(f"\nBest model by F1: {best}")

    plot_metric_comparison(results)
    plot_confusion_matrices(results)

    for path in (COMPARISON_PATH, METRIC_CHART_PATH, CM_CHART_PATH):
        print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run()
