"""Plot the classical classifiers against the similar-case vote on the test split from saved results."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from build_metadata import require
from classical import (
    EMBEDDING,
    LABELS,
    LOGISTIC_REGRESSION,
    METADATA,
    NO_MODEL,
    RESULTS_DIR,
    SEEDS_FILE,
    SUMMARY_FILE,
    VOTE,
    VOTE_K,
    load_setups,
)
from embed import MODELS, SOURCES
from plot_search import FIGURES_DIR, SEEN_SETUPS, TEXT_COLOR, UNSEEN_SETUPS, save_figure

CONFUSION_MODEL = "panderm"
METRIC = "balanced_accuracy"
GUESSING = 0.5

# Okabe-Ito colors, readable with color vision deficiencies; the markers differ as well.
METHODS = {
    "embedding": {
        "label": "Logistic Regression, embeddings",
        "method": LOGISTIC_REGRESSION,
        "features": EMBEDDING,
        "color": "#0072B2",
        "marker": "o",
    },
    "vote": {
        "label": f"Qdrant vote of {VOTE_K} similar cases",
        "method": VOTE,
        "features": EMBEDDING,
        "color": "#E69F00",
        "marker": "s",
    },
    "metadata": {
        "label": "Logistic Regression, age and body site only",
        "method": LOGISTIC_REGRESSION,
        "features": METADATA,
        "color": "#CC79A7",
        "marker": "^",
    },
}
OFFSETS = dict(zip(METHODS, [-0.25, 0.0, 0.25]))
CONFUSION_METHODS = {
    "Logistic Regression, embeddings (seed 0)": METHODS["embedding"],
    f"Qdrant vote (k = {VOTE_K})": METHODS["vote"],
}


def read_results(name: str) -> pd.DataFrame:
    # Only empty cells are missing, so the model name "none" stays text.
    return pd.read_csv(RESULTS_DIR / name, keep_default_na=False, na_values=[""])


def select(table: pd.DataFrame, method: dict, model: str, setup: str, source: str) -> pd.DataFrame:
    rows = table[
        (table["method"] == method["method"])
        & (table["features"] == method["features"])
        & (table["model"] == (NO_MODEL if method["features"] == METADATA else model))
        & (table["setup"] == setup)
        & (table["test_source"] == source)
    ]
    require(not rows.empty, f"no rows for {method['label']} {model} {setup} {source}")
    return rows


def setup_order(setups: list[dict], source: str) -> list[str]:
    """Setups with the source in training first, then those without, each in the order of setups.json."""
    seen = [setup["name"] for setup in setups if source in setup["train_sources"]]
    return seen + [setup["name"] for setup in setups if source not in setup["train_sources"]]


def plot_vs_vote(summary: pd.DataFrame, setups: list[dict]) -> None:
    scores = summary[summary["metric"] == METRIC]
    fig, axes = plt.subplots(len(MODELS), len(SOURCES), figsize=(15, 8.5), sharey=True)
    for row_axes, model in zip(axes, sorted(MODELS)):
        for ax, source in zip(row_axes, SOURCES):
            order = setup_order(setups, source)
            seen = sum(source in setup["train_sources"] for setup in setups)
            for key, method in METHODS.items():
                values = pd.concat([select(scores, method, model, setup, source) for setup in order])
                ax.errorbar(
                    np.arange(len(order)) + OFFSETS[key],
                    values["mean"],
                    yerr=[values["mean"] - values["ci_low"], values["ci_high"] - values["mean"]],
                    fmt=method["marker"],
                    color=method["color"],
                    markersize=7,
                    capsize=3,
                    elinewidth=1.2,
                )
            ax.axhline(GUESSING, color="#666666", linestyle="--", linewidth=1)
            ax.axvline(seen - 0.5, color="#c2c2c2", linewidth=1)
            groups = {"source in training": (seen - 1) / 2, "source not in training": (seen + len(order) - 1) / 2}
            for text, center in groups.items():
                ax.text(
                    center,
                    0.98,
                    text,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=9,
                    color="#666666",
                )
            ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
            ax.set_title(f"{model}: test images from {source}")
            ax.grid(axis="x", visible=False)
        row_axes[0].set_ylabel("Balanced accuracy (95% interval)")
    for ax in axes[-1]:
        ax.set_xlabel("Training sources (setup)")

    handles = [
        Line2D(
            [], [], marker=method["marker"], linestyle="none", color=method["color"], markersize=7, label=method["label"]
        )
        for method in METHODS.values()
    ]
    handles.append(Line2D([], [], color="#666666", linestyle="--", linewidth=1, label=f"guessing ({GUESSING})"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save_figure(fig, "A4_test_vs_vote.png")


def plot_confusion(seeds: pd.DataFrame, setups: list[dict]) -> None:
    columns = [
        (setup_of, name, method)
        for setup_of in [SEEN_SETUPS, UNSEEN_SETUPS]
        for name, method in CONFUSION_METHODS.items()
    ]
    train_sources = {setup["name"]: setup["train_sources"] for setup in setups}
    fig, axes = plt.subplots(len(SOURCES), len(columns), figsize=(14, 10.5), layout="constrained")
    for row_axes, source in zip(axes, SOURCES):
        for ax, (setup_of, name, method) in zip(row_axes, columns):
            setup = setup_of[source]
            rows = select(seeds, method, CONFUSION_MODEL, setup, source)
            if method["method"] == LOGISTIC_REGRESSION:
                rows = rows[rows["seed"] == 0]
            require(len(rows) == 1, f"expected one row for {name} {setup} {source}")
            counts = rows.iloc[0][["tn", "fp", "fn", "tp"]].to_numpy(dtype=int).reshape(2, 2)
            shares = 100 * counts / counts.sum(axis=1, keepdims=True)
            image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=100)
            for (true, predicted), share in np.ndenumerate(shares):
                ax.text(
                    predicted,
                    true,
                    f"{share:.1f}%\n{counts[true, predicted]} images",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if share > 60 else TEXT_COLOR,
                )
            ax.set_xticks(range(len(LABELS)), LABELS)
            ax.set_yticks(range(len(LABELS)), LABELS)
            ax.set_xlabel("Predicted class")
            ax.grid(False)
            in_training = "in" if source in train_sources[setup] else "not in"
            ax.set_title(f"{name}\nsetup {setup} ({source} {in_training} training)", fontsize=9)
        row_axes[0].set_ylabel(f"Test images from {source}\nTrue class")
    fig.colorbar(image, ax=axes, shrink=0.5, label="Share of the true class (%)")
    fig.suptitle(f"Confusion matrices on the test images, {CONFUSION_MODEL} embeddings")
    save_figure(fig, "A4_confusion.png")


def main() -> None:
    setups = list(load_setups().values())
    FIGURES_DIR.mkdir(exist_ok=True)
    plot_vs_vote(read_results(SUMMARY_FILE), setups)
    plot_confusion(read_results(SEEDS_FILE), setups)


if __name__ == "__main__":
    main()
