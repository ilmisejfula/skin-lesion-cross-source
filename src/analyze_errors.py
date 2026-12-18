"""Describe the test errors of Logistic Regression on embeddings and of the similar-case vote from saved results."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_metadata import REPO_ROOT, require
from classical import (
    EMBEDDING,
    EVALUATION_DIRS,
    EVALUATION_SPLITS,
    LABELS,
    LOGISTIC_REGRESSION,
    PREDICTIONS_FILE,
    RESULTS_DIR,
    SEEDS_FILE,
    TEST_SPLIT,
    THRESHOLD,
    UNIT_COLUMNS,
    VOTE,
    VOTE_K,
    find_complete_run,
    load_images,
    load_setups,
    save_rows,
    setup_rows,
    version_name,
    vote_scores,
)
from embed import MODELS, SOURCES
from measure_shortcuts import SHORTCUTS_PATH
from plot_search import FIGURES_DIR, MISMATCH_COLOR, SEEN_SETUPS, UNSEEN_SETUPS, save_figure, show_image

RUNS_DIR = EVALUATION_DIRS[TEST_SPLIT] / "runs"
DIAGNOSIS_PATH = RESULTS_DIR / "A4_errors_diagnosis.csv"
AGREEMENT_PATH = RESULTS_DIR / "A4_errors_agreement.csv"
BORDER_PATH = RESULTS_DIR / "A4_errors_border.csv"

BORDER_SOURCES = ["ham10000", "bcn20000"]
FIGURE_MODEL = "panderm"
EXAMPLES_PER_GROUP = 3
MISSED = "Malignant, called benign (lowest probability)"
FALSE_ALARM = "Benign, called malignant (highest probability)"
FIGURES = {"A4_errors_seen.png": SEEN_SETUPS, "A4_errors_unseen.png": UNSEEN_SETUPS}

DIAGNOSIS_SHOWN = ["diagnosis", "label", "images", "training_images", "classifier_error_rate", "vote_error_rate"]
AGREEMENT_SHOWN = ["label", "images", "both_right", "only_classifier_right", "only_vote_right", "both_wrong"]
BORDER_SHOWN = ["label", "dark_border", "images", "classifier_error_rate", "vote_error_rate"]


def load_test_images(images: pd.DataFrame) -> pd.DataFrame:
    """Labelled test images with their dark border flag; pad_ufes_20 has none."""
    test = images[images["split"] == TEST_SPLIT]
    shortcuts = pd.read_csv(SHORTCUTS_PATH).set_index("image_id")["has_dark_border"]
    needed = test.loc[test["source"].isin(BORDER_SOURCES), "image_id"]
    missing = int((~needed.isin(shortcuts.index)).sum())
    require(missing == 0, f"{missing} test images of ham10000 or bcn20000 have no row in {SHORTCUTS_PATH.name}")
    return test.assign(dark_border=test["image_id"].map(shortcuts))


def predictions(test: pd.DataFrame, model: str, setup_name: str) -> pd.DataFrame:
    """Test images with the seed 0 probability of the classifier and the vote share, and which method is wrong."""
    name = version_name({"classifier": LOGISTIC_REGRESSION, "features": EMBEDDING, "model": model})
    folder = find_complete_run(RUNS_DIR, name, setup_name)
    require(folder is not None, f"no complete run folder for {name} {setup_name}")
    saved = pd.read_csv(folder / PREDICTIONS_FILE)
    scores = {
        "probability": saved[saved["evaluated"]].set_index("image_id")["probability_seed_0"],
        "vote_share": vote_scores(TEST_SPLIT, model, setup_name),
    }
    for column, values in scores.items():
        require(
            len(values) == len(test) and set(values.index) == set(test["image_id"]),
            f"{name} {setup_name}: the images of {column} differ from the labelled test images",
        )
    frame = test.assign(**{column: values.loc[test["image_id"]].to_numpy() for column, values in scores.items()})
    return frame.assign(
        classifier_wrong=(frame["probability"] >= THRESHOLD).astype(int) != frame["label"],
        vote_wrong=(frame["vote_share"] >= THRESHOLD).astype(int) != frame["label"],
        malignant_votes=(frame["vote_share"] * VOTE_K).round().astype(int),
    )


def stored_counts(seeds: pd.DataFrame, method: str, model: str, setup_name: str, source: str) -> pd.Series:
    rows = seeds[
        (seeds["method"] == method)
        & (seeds["model"] == model)
        & (seeds["setup"] == setup_name)
        & (seeds["test_source"] == source)
    ]
    if method == LOGISTIC_REGRESSION:
        rows = rows[(rows["features"] == EMBEDDING) & (rows["seed"] == 0)]
    require(len(rows) == 1, f"{SEEDS_FILE}: expected one row for {method} {model} {setup_name} {source}")
    return rows.iloc[0]


def check_counts(frames: dict[tuple[str, str], pd.DataFrame]) -> None:
    """False positives and false negatives must equal those in A4_test_seeds.csv."""
    seeds = pd.read_csv(RESULTS_DIR / SEEDS_FILE, keep_default_na=False, na_values=[""])
    for (model, setup_name), frame in frames.items():
        for source, part in frame.groupby("source"):
            truth = part["label"] == 1
            for method, score in [(LOGISTIC_REGRESSION, "probability"), (VOTE, "vote_share")]:
                predicted = part[score] >= THRESHOLD
                stored = stored_counts(seeds, method, model, setup_name, source)
                counts = {"fp": int((predicted & ~truth).sum()), "fn": int((~predicted & truth).sum())}
                differing = [name for name, value in counts.items() if stored[name] != value]
                require(
                    not differing,
                    f"{method} {model} {setup_name} {source}: {', '.join(differing)} differ from {SEEDS_FILE}",
                )


def error_counts(part: pd.DataFrame) -> dict[str, float]:
    images = len(part)
    counts = {}
    for method in ["classifier", "vote"]:
        errors = int(part[f"{method}_wrong"].sum())
        counts[f"{method}_errors"] = errors
        counts[f"{method}_error_rate"] = errors / images if images else np.nan
    return counts


def diagnosis_rows(part: pd.DataFrame, keys: dict, training: pd.Series) -> list[dict]:
    return [
        {
            **keys,
            "diagnosis": diagnosis,
            "label": label,
            "images": len(group),
            "lesions": group["lesion_id"].nunique(),
            "training_images": int(training.get(diagnosis, 0)),
            **error_counts(group),
        }
        for (diagnosis, label), group in part.groupby(["diagnosis", "benign_malignant"])
    ]


def agreement_rows(part: pd.DataFrame, keys: dict) -> list[dict]:
    rows = []
    for label in ["all", *LABELS]:
        group = part if label == "all" else part[part["benign_malignant"] == label]
        classifier_right, vote_right = ~group["classifier_wrong"], ~group["vote_wrong"]
        rows.append(
            {
                **keys,
                "label": label,
                "images": len(group),
                "both_right": int((classifier_right & vote_right).sum()),
                "only_classifier_right": int((classifier_right & ~vote_right).sum()),
                "only_vote_right": int((~classifier_right & vote_right).sum()),
                "both_wrong": int((~classifier_right & ~vote_right).sum()),
            }
        )
    return rows


def border_rows(part: pd.DataFrame, keys: dict) -> list[dict]:
    rows = []
    for label in LABELS:
        for dark_border in [True, False]:
            group = part[(part["benign_malignant"] == label) & (part["dark_border"] == dark_border)]
            rows.append(
                {**keys, "label": label, "dark_border": dark_border, "images": len(group), **error_counts(group)}
            )
    return rows


def error_tables(
    images: pd.DataFrame, setups: dict[str, dict], frames: dict[tuple[str, str], pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    diagnosis, agreement, border = [], [], []
    for (model, setup_name), frame in frames.items():
        setup = setups[setup_name]
        training = images.iloc[setup_rows(images, setup, "train")]["diagnosis"].value_counts()
        for source in SOURCES:
            part = frame[frame["source"] == source]
            keys = {
                "model": model,
                "setup": setup_name,
                "test_source": source,
                "source_in_training": source in setup["train_sources"],
            }
            diagnosis += diagnosis_rows(part, keys, training)
            agreement += agreement_rows(part, keys)
            if source in BORDER_SOURCES:
                border += border_rows(part, keys)
    return {"diagnosis": pd.DataFrame(diagnosis), "agreement": pd.DataFrame(agreement), "border": pd.DataFrame(border)}


def error_examples(part: pd.DataFrame, source: str) -> dict[str, list]:
    """Worst missed malignant and benign called malignant images, each lesion (pad_ufes_20: patient) once."""
    unit = UNIT_COLUMNS[source]
    missed = part[(part["label"] == 1) & (part["probability"] < THRESHOLD)]
    false_alarms = part[(part["label"] == 0) & (part["probability"] >= THRESHOLD)]
    candidates = {
        MISSED: missed.sort_values("probability", kind="stable"),
        FALSE_ALARM: false_alarms.sort_values("probability", ascending=False, kind="stable"),
    }
    used = set()
    examples = {}
    for heading, rows in candidates.items():
        chosen = []
        for row in rows.itertuples():
            if len(chosen) == EXAMPLES_PER_GROUP:
                break
            if getattr(row, unit) not in used:
                used.add(getattr(row, unit))
                chosen.append(row)
        examples[heading] = chosen
    return examples


def plot_errors(
    frames: dict[tuple[str, str], pd.DataFrame], setups: dict[str, dict], setup_of: dict[str, str], name: str
) -> None:
    fig = plt.figure(figsize=(15, 3.8 * len(SOURCES)), layout="constrained")
    fig.suptitle(
        f"Errors of Logistic Regression on {FIGURE_MODEL} embeddings, test images (threshold {THRESHOLD})",
        fontsize=13,
    )
    for row_figure, source in zip(fig.subfigures(len(SOURCES), 1), SOURCES):
        setup_name = setup_of[source]
        seen = source in setups[setup_name]["train_sources"]
        row_figure.suptitle(
            f"Test source {source}, setup {setup_name} ({source} {'in' if seen else 'not in'} training)",
            fontweight="bold",
        )
        frame = frames[FIGURE_MODEL, setup_name]
        examples = error_examples(frame[frame["source"] == source], source)
        for group_figure, (heading, chosen) in zip(row_figure.subfigures(1, len(examples)), examples.items()):
            group_figure.suptitle(heading, fontsize=10)
            for position, ax in enumerate(group_figure.subplots(1, EXAMPLES_PER_GROUP)):
                if position >= len(chosen):
                    ax.axis("off")
                    continue
                example = chosen[position]
                title = (
                    f"{example.diagnosis}\nprobability malignant {example.probability:.2f}\n"
                    f"{example.malignant_votes} of {VOTE_K} similar cases malignant"
                )
                show_image(ax, source, example.image_id, title, MISMATCH_COLOR)
    save_figure(fig, name)


def print_tables(tables: dict[str, pd.DataFrame]) -> None:
    shown = {"diagnosis": DIAGNOSIS_SHOWN, "agreement": AGREEMENT_SHOWN, "border": BORDER_SHOWN}
    for setup_of in FIGURES.values():
        for source, setup_name in setup_of.items():
            print(f"\n=== {FIGURE_MODEL}, setup {setup_name}, test source {source}")
            for name, columns in shown.items():
                table = tables[name]
                part = table[
                    (table["model"] == FIGURE_MODEL) & (table["setup"] == setup_name) & (table["test_source"] == source)
                ]
                if not part.empty:
                    print(f"\n{name}")
                    print(part[columns].round(3).to_string(index=False))


def main() -> None:
    images = load_images(EVALUATION_SPLITS[TEST_SPLIT])
    setups = load_setups()
    test = load_test_images(images)
    frames = {(model, name): predictions(test, model, name) for model in sorted(MODELS) for name in setups}
    check_counts(frames)
    print(f"Check passed: false positives and false negatives match {SEEDS_FILE} for every model, setup and source")

    tables = error_tables(images, setups, frames)
    paths = {"diagnosis": DIAGNOSIS_PATH, "agreement": AGREEMENT_PATH, "border": BORDER_PATH}
    for name, path in paths.items():
        save_rows(tables[name], path)
    print_tables(tables)

    print()
    for path in paths.values():
        print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()}")
    FIGURES_DIR.mkdir(exist_ok=True)
    for name, setup_of in FIGURES.items():
        plot_errors(frames, setups, setup_of, name)


if __name__ == "__main__":
    main()
