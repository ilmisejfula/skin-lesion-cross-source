"""Plot the similar-case search results on the test split from saved results; no new search is run."""

import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

from build_metadata import REPO_ROOT
from embed import SOURCES, VECTORS_DIR
from evaluate_search import RESULTS_DIR, SETUPS_PATH, load_used
from load_qdrant import SAMPLE_SEED
from standardize_images import output_path

FIGURES_DIR = REPO_ROOT / "figures"
VOTE_PATH = RESULTS_DIR / "A3_search_vote_test.csv"
DPI = 200

VOTE_K = 5
VOTE_METRIC = "balanced_accuracy"
EXAMPLE_MODEL = "panderm"
EXAMPLE_RESULTS = 5
THUMBNAIL = 256
SEEN_SETUPS = {"ham10000": "ham", "bcn20000": "bcn", "pad_ufes_20": "pad"}
UNSEEN_SETUPS = {"ham10000": "bcn_pad", "bcn20000": "ham_pad", "pad_ufes_20": "ham_bcn"}
LABELS = ["benign", "malignant"]

# Colorblind-safe categorical slots for the models; status colors for a matching or wrong label.
MODEL_COLORS = {"dinov2": "#257de0", "panderm": "#f47230"}
MATCH_COLOR = "#0aac23"
MISMATCH_COLOR = "#dc3c3d"
QUERY_COLOR = "#666666"
TEXT_COLOR = "#191919"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": "#666666",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e7e7e7",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "legend.frameon": False,
    }
)


def save_figure(fig: plt.Figure, name: str) -> None:
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()}")


def plot_vote(setups: list[dict]) -> None:
    votes = pd.read_csv(VOTE_PATH)
    votes = votes[votes["k"] == VOTE_K]
    names = [setup["name"] for setup in setups]
    stored_sources = {setup["name"]: setup["train_sources"] for setup in setups}
    offsets = dict(zip(MODEL_COLORS, [-0.12, 0.12]))

    fig, axes = plt.subplots(1, len(SOURCES), figsize=(14, 4), sharey=True)
    for ax, source in zip(axes, SOURCES):
        for model, color in MODEL_COLORS.items():
            rows = votes[(votes["model"] == model) & (votes["query_source"] == source)].set_index("setup")
            for x, name in enumerate(names):
                seen = source in stored_sources[name]
                ax.plot(
                    x + offsets[model],
                    rows.loc[name, VOTE_METRIC],
                    marker="o",
                    markersize=8,
                    linestyle="none",
                    color=color,
                    markerfacecolor=color if seen else "white",
                    markeredgewidth=2,
                )
        ax.axhline(0.5, color="#666666", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_xlabel("Stored sources (setup)")
        ax.set_title(f"Test queries from {source}")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(f"Balanced accuracy, vote of {VOTE_K} lesions")

    handles = [Patch(color=color, label=model) for model, color in MODEL_COLORS.items()]
    handles += [
        Line2D([], [], marker="o", linestyle="none", color="#666666", markersize=8, label="source stored"),
        Line2D(
            [], [], marker="o", linestyle="none", color="#666666", markerfacecolor="white", markeredgewidth=2,
            markersize=8, label="source not stored",
        ),
        Line2D([], [], color="#666666", linestyle="--", linewidth=1, label="chance (0.5)"),
    ]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save_figure(fig, "A3_vote_test.png")


def example_queries(used: pd.DataFrame) -> pd.DataFrame:
    """One random benign and one random malignant test query per source, chosen before looking at results."""
    test = used[(used["split"] == "test") & used["benign_malignant"].isin(LABELS)].sort_values("image_id")
    picks = [
        test[(test["source"] == source) & (test["benign_malignant"] == label)].sample(n=1, random_state=SAMPLE_SEED)
        for source in SOURCES
        for label in LABELS
    ]
    return pd.concat(picks, ignore_index=True)


def label_results(setup: str) -> pd.DataFrame:
    results = pd.read_parquet(VECTORS_DIR / f"search_test_{EXAMPLE_MODEL}_{setup}.parquet")
    return results[results["search"] == "label"].set_index("query_image_id")


def show_image(ax: plt.Axes, source: str, image_id: str, title: str, border: str) -> None:
    with Image.open(output_path(source, image_id)) as image:
        image.thumbnail((THUMBNAIL, THUMBNAIL))
        ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border)
        spine.set_linewidth(4)
    ax.set_title(title, fontsize=8, color=TEXT_COLOR)


def plot_examples(queries: pd.DataFrame, setup_of: dict[str, str], name: str) -> None:
    results = {setup: label_results(setup) for setup in set(setup_of.values())}
    fig, axes = plt.subplots(len(queries), EXAMPLE_RESULTS + 1, figsize=(13, 2.6 * len(queries)))
    for row_axes, query in zip(axes, queries.itertuples()):
        setup = setup_of[query.source]
        result = results[setup].loc[query.image_id]
        show_image(
            row_axes[0],
            query.source,
            query.image_id,
            f"Query: {query.diagnosis}\n{query.source}\n{query.benign_malignant}",
            QUERY_COLOR,
        )
        row_axes[0].set_ylabel(f"stored: {setup}", fontsize=9)
        for ax, image_id, source, diagnosis, label, score in zip(
            row_axes[1:], result["image_ids"], result["sources"], result["diagnoses"], result["labels"], result["scores"]
        ):
            match = label == query.benign_malignant
            title = f"{diagnosis}\n{source}\nsimilarity {score:.3f}, {'match' if match else 'no match'}"
            show_image(ax, source, image_id, title, MATCH_COLOR if match else MISMATCH_COLOR)

    handles = [
        Patch(facecolor="white", edgecolor=MATCH_COLOR, linewidth=3, label="same benign or malignant label"),
        Patch(facecolor="white", edgecolor=MISMATCH_COLOR, linewidth=3, label="other label"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save_figure(fig, name)


def main() -> None:
    setups = json.loads(SETUPS_PATH.read_text(encoding="utf-8"))
    FIGURES_DIR.mkdir(exist_ok=True)
    plot_vote(setups)

    queries = example_queries(load_used())
    plot_examples(queries, SEEN_SETUPS, "A3_examples_seen.png")
    plot_examples(queries, UNSEEN_SETUPS, "A3_examples_unseen.png")


if __name__ == "__main__":
    main()
