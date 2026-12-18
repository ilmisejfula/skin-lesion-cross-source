"""Train classical benign versus malignant classifiers (RQ2) on the image embeddings: timing, class weight, tuning
and the final evaluation against the similar-case vote."""

import argparse
import json
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import REPO_ROOT, examples, require
from embed import EMBEDDING_DIM, MODELS, SOURCES, VECTORS_DIR

SETUPS_PATH = REPO_ROOT / "configs" / "setups.json"
RESULTS_DIR = REPO_ROOT / "results"
TIMING_PATH = RESULTS_DIR / "A4_timing.csv"
CLASS_WEIGHT_PATH = RESULTS_DIR / "A4_class_weight_val.csv"
TUNING_PATH = RESULTS_DIR / "A4_tuning.csv"
SELECTED_PATH = RESULTS_DIR / "A4_tuning_selected.csv"

SEED = 0
LABELS = ["benign", "malignant"]
POSITIVE_LABEL = "malignant"
SPLITS = ["train", "val"]
TEST_SPLIT = "test"
THRESHOLD = 0.5
MAX_ITER = 5000
N_TREES = 500

LOGISTIC_REGRESSION = "logistic_regression"
RANDOM_FOREST = "random_forest"
CLASSIFIERS = [LOGISTIC_REGRESSION, RANDOM_FOREST]

TIMING_SETUP = "ham_bcn"
TIMING_SIZES = [2000, 4000]
TIMING_SETTINGS = {
    LOGISTIC_REGRESSION: [{"alpha": 100000}, {"alpha": 0.1}],
    RANDOM_FOREST: [{"min_samples_leaf": 1, "max_features": 0.01}, {"min_samples_leaf": 1, "max_features": 0.3}],
}

CLASS_WEIGHTS = {"none": None, "balanced": "balanced"}
DEFAULT_SETTINGS = {
    LOGISTIC_REGRESSION: {"alpha": 1},
    RANDOM_FOREST: {"min_samples_leaf": 1, "max_features": "sqrt"},
}
SUMMARY_METRICS = ["macro_f1", "balanced_accuracy"]

EMBEDDING = "embedding"
EMBEDDING_METADATA = "embedding_metadata"
METADATA = "metadata"
NO_MODEL = "none"
EMBEDDING_COLUMNS = [f"embedding_{i}" for i in range(EMBEDDING_DIM)]

TUNING_CLASS_WEIGHT = "balanced"
N_TRIES = 20
ROUNDS = [1, 2]
LOG_RANGES = {
    1: {"alpha": (0.1, 100000), "max_features": (0.01, 0.3)},
    2: {"alpha": (0.001, 100000), "max_features": (0.01, 1.0)},
}
SAMPLER_SEEDS = {1: 0, 2: 1}
LEAF_VALUES = [1, 2, 4, 8, 16, 32]
PARAMETERS = ["alpha", "max_features", "min_samples_leaf"]
# Share of a log range at each end that counts as its edge.
EDGE_SHARE = 0.1
# Range ends that are natural limits of a parameter and never count as an edge.
NATURAL_LIMITS = {("max_features", 1.0)}
SERIES_KEYS = ["features", "model", "classifier", "setup"]
TRY_KEYS = ["round", *SERIES_KEYS, "try"]

EVALUATION_SEEDS = [0, 1, 2, 3, 4]
EVALUATION_SPLITS = {"val": SPLITS, TEST_SPLIT: [*SPLITS, TEST_SPLIT]}
EVALUATION_DIRS = {"val": REPO_ROOT / "cache" / "A4_rehearsal", TEST_SPLIT: REPO_ROOT}
SEEDS_FILE = "A4_test_seeds.csv"
SUMMARY_FILE = "A4_test_summary.csv"
VS_VOTE_FILE = "A4_test_vs_vote.csv"
PREDICTIONS_FILE = "predictions.csv"
CLASSIFIER_CODES = {LOGISTIC_REGRESSION: "LR", RANDOM_FOREST: "RF"}
CHECKED_CONFIG = ["version", "settings", "seeds", "split", "n_trees"]

VOTE = "vote"
MOST_COMMON_CLASS = "most_common_class"
VOTE_K = 5
VOTE_TOLERANCE = 1e-9
VOTE_CHECKED = ["balanced_accuracy", "macro_f1", "sensitivity", "specificity", "roc_auc"]
# Setups without pad_ufes_20 in training also predict all its loaded images, saved but not scored.
EXTRA_SOURCE = "pad_ufes_20"
EXTRA_SETUPS = ["ham", "bcn", "ham_bcn"]

UNIT_COLUMNS = {"ham10000": "lesion_id", "bcn20000": "lesion_id", "pad_ufes_20": "patient_id"}
N_DRAWS = 1000
BOOTSTRAP_SEED = 0
CI_PERCENTILES = [2.5, 97.5]
METRICS = ["accuracy", "balanced_accuracy", "macro_f1", "sensitivity", "specificity", "roc_auc"]
COUNTS = ["tn", "fp", "fn", "tp"]
RESULT_KEYS = ["method", "features", "model", "setup", "test_source", "source_in_training"]


def load_images(splits: list[str] = SPLITS) -> pd.DataFrame:
    """Labelled used images of the given splits; test images are dropped first unless test is one of them."""
    table = pd.read_parquet(METADATA_PATH)
    if TEST_SPLIT not in splits:
        table = table[~table["split"].isin([TEST_SPLIT])]
    images = table[
        table["exclude_reason"].isna() & table["split"].isin(splits) & table["benign_malignant"].isin(LABELS)
    ]
    repeated = images.loc[images["image_id"].duplicated(keep=False), "image_id"].unique()
    require(len(repeated) == 0, f"image_id values that occur more than once: {examples(repeated)}")
    images = images.sort_values(["source", "image_id"], ignore_index=True)
    return images.assign(label=(images["benign_malignant"] == POSITIVE_LABEL).astype(int))


def load_embeddings(model: str, images: pd.DataFrame) -> np.ndarray:
    """Return the embedding of every image in the row order of images; other stored images are ignored."""
    embeddings = np.empty((len(images), EMBEDDING_DIM), dtype=np.float32)
    for source in SOURCES:
        rows = (images["source"] == source).to_numpy()
        image_ids = images.loc[rows, "image_id"]
        with np.load(VECTORS_DIR / model / f"{source}.npz") as vectors:
            stored = pd.Index(vectors["image_ids"])
            repeated = stored[stored.duplicated()].unique()
            require(repeated.empty, f"{model}/{source}: image_ids stored more than once: {examples(repeated)}")
            missing = image_ids[~image_ids.isin(stored)]
            require(missing.empty, f"{model}/{source}: {len(missing)} images have no embedding: {examples(missing)}")
            embeddings[rows] = vectors["embeddings"][stored.get_indexer(image_ids)]
    return embeddings


def metadata_table(images: pd.DataFrame) -> pd.DataFrame:
    """Age and site in the row order of images, with every missing site as NaN so the imputer finds it."""
    return pd.DataFrame(
        {
            "age": images["age"].to_numpy(dtype=float, na_value=np.nan),
            "site": pd.Series(images["site"].to_numpy(dtype=object, na_value=np.nan), dtype=object),
        }
    )


def feature_table(features: str, embeddings: np.ndarray | None, metadata: pd.DataFrame) -> np.ndarray | pd.DataFrame:
    if features == EMBEDDING:
        return embeddings
    if features == METADATA:
        return metadata
    return pd.concat([pd.DataFrame(embeddings, columns=EMBEDDING_COLUMNS), metadata], axis=1)


def take(features: np.ndarray | pd.DataFrame, rows: np.ndarray) -> np.ndarray | pd.DataFrame:
    return features.iloc[rows] if isinstance(features, pd.DataFrame) else features[rows]


def load_setups() -> dict[str, dict]:
    return {setup["name"]: setup for setup in json.loads(SETUPS_PATH.read_text(encoding="utf-8"))}


def setup_rows(images: pd.DataFrame, setup: dict, split: str) -> np.ndarray:
    return np.flatnonzero((images["source"].isin(setup["train_sources"]) & (images["split"] == split)).to_numpy())


def build_model(
    classifier: str, class_weight: str | None, settings: dict, seed: int = SEED, n_trees: int = N_TREES
) -> LogisticRegression | RandomForestClassifier:
    if classifier == LOGISTIC_REGRESSION:
        return LogisticRegression(
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=MAX_ITER,
            class_weight=class_weight,
            random_state=seed,
            **settings,
        )
    return RandomForestClassifier(
        n_estimators=n_trees,
        max_depth=None,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=seed,
        **settings,
    )


def metadata_preprocessor(classifier: str, features: str) -> ColumnTransformer:
    """Logistic Regression gets standardized embedding and age; one-hot site columns stay 0 and 1."""
    scale = classifier == LOGISTIC_REGRESSION
    age = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()) if scale else SimpleImputer(strategy="median")
    site = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    )
    columns = [("age", age, ["age"]), ("site", site, ["site"])]
    if features == EMBEDDING_METADATA:
        columns.insert(0, ("embedding", StandardScaler() if scale else "passthrough", EMBEDDING_COLUMNS))
    return ColumnTransformer(columns)


def build_pipeline(
    classifier: str,
    class_weight: str | None,
    settings: dict,
    features: str = EMBEDDING,
    seed: int = SEED,
    n_trees: int = N_TREES,
) -> Pipeline:
    if features != EMBEDDING:
        steps = [("preprocess", metadata_preprocessor(classifier, features))]
    elif classifier == LOGISTIC_REGRESSION:
        steps = [("scaler", StandardScaler())]
    else:
        steps = []
    return Pipeline([*steps, ("classifier", build_model(classifier, class_weight, settings, seed, n_trees))])


def fit(pipeline: Pipeline, features: np.ndarray | pd.DataFrame, labels: np.ndarray) -> dict:
    """Fit the pipeline; iterations and convergence are reported for Logistic Regression only."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = time.perf_counter()
        pipeline.fit(features, labels)
        seconds = time.perf_counter() - start
    converged = True
    for warning in caught:
        if issubclass(warning.category, ConvergenceWarning):
            converged = False
        else:
            warnings.warn(warning.message, warning.category)

    model = pipeline.named_steps["classifier"]
    if not isinstance(model, LogisticRegression):
        return {"fit_seconds": seconds, "iterations": None, "converged": None}
    return {"fit_seconds": seconds, "iterations": int(model.n_iter_[0]), "converged": converged}


def malignant_probability(pipeline: Pipeline, features: np.ndarray | pd.DataFrame) -> np.ndarray:
    classes = list(pipeline.classes_)
    return pipeline.predict_proba(features)[:, classes.index(1)]


def validation_metrics(truth: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    prediction = (probability >= THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(truth, prediction),
        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, average="macro", labels=[0, 1], zero_division=0),
        "sensitivity": recall_score(truth, prediction, pos_label=1, zero_division=0),
        "specificity": recall_score(truth, prediction, pos_label=0, zero_division=0),
        "roc_auc": roc_auc_score(truth, probability),
    }


def fit_and_validate(
    pipeline: Pipeline, features: np.ndarray | pd.DataFrame, labels: np.ndarray, train: np.ndarray, val: np.ndarray
) -> dict:
    result = fit(pipeline, take(features, train), labels[train])
    probability = malignant_probability(pipeline, take(features, val))
    return {
        "train_images": len(train),
        "val_images": len(val),
        **validation_metrics(labels[val], probability),
        "fit_seconds": result["fit_seconds"],
        "converged": result["converged"],
    }


def setting_name(settings: dict) -> str:
    return ", ".join(f"{key}={value}" for key, value in settings.items())


def save_rows(rows: list[dict] | pd.DataFrame, path: Path) -> None:
    # Nullable dtypes keep integer columns as integers next to empty cells.
    pd.DataFrame(rows).convert_dtypes().to_csv(path, index=False)


def print_section(title: str, frame: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(frame.to_string())


def print_counts(images: pd.DataFrame) -> None:
    counts = pd.crosstab([images["source"], images["split"]], images["benign_malignant"])
    print_section("Images per source, split and label", counts.reindex(columns=LABELS, fill_value=0))


def run_timing(images: pd.DataFrame) -> None:
    setup = load_setups()[TIMING_SETUP]
    train = setup_rows(images, setup, "train")
    labels = images["label"].to_numpy()
    subsets = {}
    for size in TIMING_SIZES:
        require(size <= len(train), f"{TIMING_SETUP}: {size} training images requested, {len(train)} available")
        subsets[size], _ = train_test_split(train, train_size=size, stratify=labels[train], random_state=SEED)

    rows = []
    for model in sorted(MODELS):
        embeddings = load_embeddings(model, images)
        for size, subset in subsets.items():
            for classifier in CLASSIFIERS:
                for settings in TIMING_SETTINGS[classifier]:
                    result = fit(build_pipeline(classifier, None, settings), embeddings[subset], labels[subset])
                    rows.append(
                        {
                            "model": model,
                            "classifier": classifier,
                            "setting": setting_name(settings),
                            "train_images": size,
                            **result,
                        }
                    )
                    save_rows(rows, TIMING_PATH)
                    print(
                        f"{model} {classifier} {setting_name(settings)}: {size} images, "
                        f"fit {result['fit_seconds']:.1f} s, iterations {result['iterations']}, "
                        f"converged {result['converged']}",
                        flush=True,
                    )
    print(f"\nWrote {TIMING_PATH.relative_to(REPO_ROOT).as_posix()}")


def run_class_weight(images: pd.DataFrame) -> None:
    setups = load_setups()
    labels = images["label"].to_numpy()

    rows = []
    for model in sorted(MODELS):
        embeddings = load_embeddings(model, images)
        for name, setup in setups.items():
            train, val = setup_rows(images, setup, "train"), setup_rows(images, setup, "val")
            for classifier in CLASSIFIERS:
                for weight_name, class_weight in CLASS_WEIGHTS.items():
                    pipeline = build_pipeline(classifier, class_weight, DEFAULT_SETTINGS[classifier])
                    row = {
                        "model": model,
                        "classifier": classifier,
                        "setup": name,
                        "class_weight": weight_name,
                        **fit_and_validate(pipeline, embeddings, labels, train, val),
                    }
                    rows.append(row)
                    save_rows(rows, CLASS_WEIGHT_PATH)
                    print(
                        f"{model} {name} {classifier} class_weight={weight_name}: "
                        f"macro F1 {row['macro_f1']:.4f}, balanced accuracy {row['balanced_accuracy']:.4f}, "
                        f"fit {row['fit_seconds']:.1f} s",
                        flush=True,
                    )

    table = pd.DataFrame(rows)
    print_section("Mean over all combinations", table.groupby("class_weight")[SUMMARY_METRICS].mean().round(4))
    print_section(
        "Mean per classifier", table.groupby(["classifier", "class_weight"])[SUMMARY_METRICS].mean().round(4)
    )
    print(f"\nWrote {CLASS_WEIGHT_PATH.relative_to(REPO_ROOT).as_posix()}")


class TuningData:
    """Labels and features shared by all tries; embeddings are loaded when first needed."""

    def __init__(self, images: pd.DataFrame) -> None:
        self.images = images
        self.setups = load_setups()
        self.labels = images["label"].to_numpy()
        self.metadata = metadata_table(images)
        self.embeddings: dict[str, np.ndarray] = {}

    def features(self, part: dict) -> np.ndarray | pd.DataFrame:
        model = part["model"]
        if model != NO_MODEL and model not in self.embeddings:
            self.embeddings[model] = load_embeddings(model, self.images)
        return feature_table(part["features"], self.embeddings.get(model), self.metadata)

    def split_rows(self, part: dict, split: str) -> np.ndarray:
        return setup_rows(self.images, self.setups[part["setup"]], split)


def tuning_series(setups: dict[str, dict]) -> list[dict]:
    series = [
        {"features": features, "model": model, "classifier": classifier, "setup": setup}
        for model in sorted(MODELS)
        for features in [EMBEDDING, EMBEDDING_METADATA]
        for classifier in CLASSIFIERS
        for setup in setups
    ]
    series += [
        {"features": METADATA, "model": NO_MODEL, "classifier": LOGISTIC_REGRESSION, "setup": setup}
        for setup in setups
    ]
    return series


def round_settings(round_: int, classifier: str) -> list[dict]:
    """The same N_TRIES settings for every series of a classifier in a round."""
    ranges = LOG_RANGES[round_]
    if classifier == LOGISTIC_REGRESSION and round_ == 2:
        return [{"alpha": float(alpha)} for alpha in np.geomspace(*ranges["alpha"], N_TRIES)]
    if classifier == LOGISTIC_REGRESSION:
        space = {"alpha": loguniform(*ranges["alpha"])}
    else:
        space = {"max_features": loguniform(*ranges["max_features"]), "min_samples_leaf": LEAF_VALUES}
    sampler = ParameterSampler(space, n_iter=N_TRIES, random_state=SAMPLER_SEEDS[round_])
    return [
        {name: int(value) if name == "min_samples_leaf" else float(value) for name, value in settings.items()}
        for settings in sampler
    ]


def try_key(round_: int, part: dict, number: int) -> tuple:
    return (round_, *(part[name] for name in SERIES_KEYS), number)


def planned_tries(round_: int, series: list[dict]) -> set[tuple]:
    return {try_key(round_, part, number) for part in series for number in range(1, N_TRIES + 1)}


def load_done_tries() -> dict[tuple, dict]:
    if not TUNING_PATH.exists():
        return {}
    # Only empty cells are missing, so the model name "none" stays a string.
    stored = pd.read_csv(TUNING_PATH, keep_default_na=False, na_values=[""])
    rows = stored.to_dict("records")
    done = {tuple(row[key] for key in TRY_KEYS): row for row in rows}
    require(len(done) == len(rows), f"{TUNING_PATH.name}: a try is stored more than once")
    return done


def require_planned(keys: set[tuple], planned: set[tuple]) -> None:
    unknown = keys - planned
    require(not unknown, f"{TUNING_PATH.name}: tries not in the current plan: {examples(unknown)}")


def check_stored_setting(row: dict, settings: dict, key: tuple) -> None:
    for name in PARAMETERS:
        expected, stored = settings.get(name), row[name]
        matches = pd.isna(stored) if expected is None else stored == expected
        require(matches, f"{TUNING_PATH.name}: try {key} has {name}={stored}, the sampled value is {expected}")


def edge_parameters(row: pd.Series) -> str:
    """Selected values at the edge of the ranges of the round the try comes from."""
    edges = []
    for name, (low, high) in LOG_RANGES[row["round"]].items():
        if pd.isna(row[name]):
            continue
        position = np.log(row[name] / low) / np.log(high / low)
        at_low = position < EDGE_SHARE and (name, low) not in NATURAL_LIMITS
        at_high = position > 1 - EDGE_SHARE and (name, high) not in NATURAL_LIMITS
        if at_low or at_high:
            edges.append(name)
    if row["min_samples_leaf"] == max(LEAF_VALUES):
        edges.append("min_samples_leaf")
    return ", ".join(edges)


def select_tries(table: pd.DataFrame, series: list[dict]) -> pd.DataFrame:
    """Best try per series by macro F1, then balanced accuracy, then the lower round and try number."""
    ranked = table.sort_values(
        ["macro_f1", "balanced_accuracy", "round", "try"], ascending=[False, False, True, True]
    )
    best = ranked.drop_duplicates(SERIES_KEYS)
    selected = pd.DataFrame(series).merge(best, on=SERIES_KEYS, how="left")[[*TRY_KEYS, *best.columns.drop(TRY_KEYS)]]
    return selected.assign(edge_parameters=selected.apply(edge_parameters, axis=1))


def largest_gap_alphas(alphas: list[float]) -> set[float]:
    """The two alpha values on either side of the largest gap between them on the log scale."""
    ordered = np.sort(alphas)
    gap = int(np.argmax(np.diff(np.log(ordered))))
    return {float(ordered[gap]), float(ordered[gap + 1])}


def second_round_series(first_selected: pd.DataFrame, gap_alphas: set[float]) -> pd.DataFrame:
    edge = first_selected["edge_parameters"] != ""
    gap = (first_selected["classifier"] == LOGISTIC_REGRESSION) & first_selected["alpha"].isin(gap_alphas)
    reason = np.select([edge & gap, edge, gap], ["edge, gap", "edge", "gap"], default="")
    chosen = first_selected.assign(reason=reason)
    return chosen.loc[edge | gap, [*SERIES_KEYS, "reason"]].reset_index(drop=True)


def run_round(
    data: TuningData, round_: int, series: list[dict], settings: dict[str, list[dict]], done: dict, rows: list
) -> None:
    total = len(series) * N_TRIES
    finished = len(planned_tries(round_, series) & set(done))
    print(f"\nRound {round_}: tries done {finished}, left {total - finished}")

    position = 0
    for part in series:
        features = None
        train, val = data.split_rows(part, "train"), data.split_rows(part, "val")
        for number, setting in enumerate(settings[part["classifier"]], start=1):
            position += 1
            key = try_key(round_, part, number)
            if key in done:
                check_stored_setting(done[key], setting, key)
                continue
            if features is None:
                features = data.features(part)

            pipeline = build_pipeline(part["classifier"], TUNING_CLASS_WEIGHT, setting, part["features"])
            row = {
                "round": round_,
                **part,
                "try": number,
                **{name: setting.get(name) for name in PARAMETERS},
                **fit_and_validate(pipeline, features, data.labels, train, val),
            }
            rows.append(row)
            save_rows(rows, TUNING_PATH)
            print(
                f"round {round_} {position}/{total} {part['features']} {part['model']} {part['classifier']} "
                f"{part['setup']} try {number}: macro F1 {row['macro_f1']:.4f}, "
                f"balanced accuracy {row['balanced_accuracy']:.4f}, fit {row['fit_seconds']:.1f} s",
                flush=True,
            )


def round_comparison(table: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    best = table.pivot_table(index=SERIES_KEYS, columns="round", values="macro_f1", aggfunc="max")
    best.columns = [f"best_macro_f1_round_{round_}" for round_ in best.columns]
    comparison = second.merge(best.reset_index(), on=SERIES_KEYS, how="left")
    return comparison.assign(difference=comparison["best_macro_f1_round_2"] - comparison["best_macro_f1_round_1"])


def run_tune(images: pd.DataFrame) -> None:
    data = TuningData(images)
    series = tuning_series(data.setups)
    settings = {
        round_: {classifier: round_settings(round_, classifier) for classifier in CLASSIFIERS} for round_ in ROUNDS
    }
    done = load_done_tries()
    rows = list(done.values())

    first_planned = planned_tries(1, series)
    require_planned({key for key in done if key[0] == 1}, first_planned)
    run_round(data, 1, series, settings[1], done, rows)

    table = pd.DataFrame(rows)
    gap_alphas = largest_gap_alphas([setting["alpha"] for setting in settings[1][LOGISTIC_REGRESSION]])
    second = second_round_series(select_tries(table[table["round"] == 1], series), gap_alphas)
    print_section("Round 2 series", second)
    second_series = second[SERIES_KEYS].to_dict("records")
    require_planned(set(done), first_planned | planned_tries(2, second_series))
    run_round(data, 2, second_series, settings[2], done, rows)

    table = pd.DataFrame(rows)
    selected = select_tries(table, series)
    save_rows(selected, SELECTED_PATH)
    shown = ["round", *SERIES_KEYS, *PARAMETERS, *SUMMARY_METRICS, "edge_parameters"]
    print_section("Selected settings", selected[shown].round(4))
    print_section("Best macro F1 per round of the round 2 series", round_comparison(table, second).round(4))
    not_converged = table.loc[table["converged"].eq(False), "round"].value_counts().reindex(ROUNDS, fill_value=0)
    print_section("Fits that did not converge per round", not_converged.rename_axis("round").to_frame("fits"))
    print(f"\nWrote {TUNING_PATH.relative_to(REPO_ROOT).as_posix()}")
    print(f"Wrote {SELECTED_PATH.relative_to(REPO_ROOT).as_posix()}")


def ratio(numerator: np.ndarray, denominator: np.ndarray, empty: float) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(numerator.shape, empty), where=denominator > 0)


def weighted_roc_auc(truth: np.ndarray, score: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """ROC AUC for each row of image weights; tied scores count half, as in roc_auc_score with sample_weight."""
    order = np.argsort(score, kind="stable")
    ordered = score[order]
    level_ends = np.flatnonzero(np.append(ordered[1:] != ordered[:-1], True))
    sorted_weights = weights[:, order]
    positive = truth[order]
    pos = np.diff(np.cumsum(sorted_weights * positive, axis=1)[:, level_ends], axis=1, prepend=0)
    neg = np.diff(np.cumsum(sorted_weights * ~positive, axis=1)[:, level_ends], axis=1, prepend=0)
    neg_below = np.cumsum(neg, axis=1) - neg
    pairs = (pos * (neg_below + 0.5 * neg)).sum(axis=1)
    return ratio(pairs, pos.sum(axis=1) * neg.sum(axis=1), np.nan)


def weighted_metrics(truth: np.ndarray, score: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics and counts for each row of image weights (draws x images)."""
    truth = truth.astype(bool)
    predicted = score >= THRESHOLD
    tp = weights @ (truth & predicted).astype(float)
    fp = weights @ (~truth & predicted).astype(float)
    fn = weights @ (truth & ~predicted).astype(float)
    tn = weights @ (~truth & ~predicted).astype(float)
    sensitivity = ratio(tp, tp + fn, np.nan)
    specificity = ratio(tn, tn + fp, np.nan)
    f1_malignant = ratio(2 * tp, 2 * tp + fp + fn, 0.0)
    f1_benign = ratio(2 * tn, 2 * tn + fn + fp, 0.0)
    return {
        "accuracy": ratio(tp + tn, tp + tn + fp + fn, np.nan),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "macro_f1": (f1_malignant + f1_benign) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": weighted_roc_auc(truth, score, weights),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def point_metrics(truth: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    values = weighted_metrics(truth, score, np.ones((1, len(truth))))
    return {
        **{metric: float(values[metric][0]) for metric in METRICS},
        **{count: int(values[count][0]) for count in COUNTS},
    }


def bootstrap_weights(units: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Image weights (draws x images): how often the unit of each image was drawn."""
    codes, unique_units = pd.factorize(units)
    n_units = len(unique_units)
    drawn = rng.integers(0, n_units, size=(N_DRAWS, n_units)) + n_units * np.arange(N_DRAWS)[:, None]
    counts = np.bincount(drawn.ravel(), minlength=N_DRAWS * n_units).reshape(N_DRAWS, n_units)
    return counts[:, codes].astype(float)


def evaluated_sources(setup: dict, split: str) -> list[str]:
    return setup["test_sources"] if split == TEST_SPLIT else setup["train_sources"]


def source_rows(images: pd.DataFrame, split: str) -> dict[str, np.ndarray]:
    """Evaluated image rows per source: the same for every setup that evaluates the source."""
    return {
        source: np.flatnonzero(((images["source"] == source) & (images["split"] == split)).to_numpy())
        for source in SOURCES
    }


def evaluated_rows(setup: dict, split: str, rows_by_source: dict[str, np.ndarray]) -> np.ndarray:
    return np.sort(np.concatenate([rows_by_source[source] for source in evaluated_sources(setup, split)]))


def predicted_rows(images: pd.DataFrame, setup: dict, evaluated: np.ndarray) -> np.ndarray:
    if setup["name"] not in EXTRA_SETUPS:
        return evaluated
    return np.union1d(evaluated, np.flatnonzero((images["source"] == EXTRA_SOURCE).to_numpy()))


def check_units(images: pd.DataFrame, rows_by_source: dict[str, np.ndarray]) -> None:
    for source, rows in rows_by_source.items():
        units = images.loc[rows, UNIT_COLUMNS[source]]
        missing = images.loc[rows[units.isna().to_numpy()], "image_id"]
        require(missing.empty, f"{source}: {len(missing)} images have no {UNIT_COLUMNS[source]}: {examples(missing)}")


def load_selected_versions(setups: dict[str, dict]) -> list[dict]:
    """The selected tuning try of every series, with its settings."""
    # Only empty cells are missing, so the model name "none" stays a string.
    selected = pd.read_csv(SELECTED_PATH, keep_default_na=False, na_values=[""])
    expected = {tuple(part.values()) for part in tuning_series(setups)}
    found = [tuple(row) for row in selected[SERIES_KEYS].itertuples(index=False)]
    require(
        len(found) == len(expected) and set(found) == expected,
        f"{SELECTED_PATH.name} does not hold exactly one row for each of the {len(expected)} series",
    )
    versions = []
    for row in selected.to_dict("records"):
        if row["classifier"] == LOGISTIC_REGRESSION:
            settings = {"alpha": float(row["alpha"])}
        else:
            settings = {"max_features": float(row["max_features"]), "min_samples_leaf": int(row["min_samples_leaf"])}
        versions.append({**{key: row[key] for key in SERIES_KEYS}, "settings": settings})
    return versions


def version_name(version: dict) -> str:
    parts = [CLASSIFIER_CODES[version["classifier"]], version["features"]]
    if version["model"] != NO_MODEL:
        parts.append(version["model"])
    return "-".join(parts)


def vote_scores(split: str, model: str, setup_name: str) -> pd.Series:
    """Share of malignant labels among the first VOTE_K returned lesions, per query image."""
    results = pd.read_parquet(VECTORS_DIR / f"search_{split}_{model}_{setup_name}.parquet")
    label = results[results["search"] == "label"]
    malignant = np.array([np.asarray(labels[:VOTE_K]) == POSITIVE_LABEL for labels in label["labels"]])
    return pd.Series(malignant.mean(axis=1), index=label["query_image_id"].to_numpy())


def check_votes(
    images: pd.DataFrame, setups: dict[str, dict], split: str, rows_by_source: dict[str, np.ndarray]
) -> dict[tuple[str, str], pd.Series]:
    """Vote scores per embedding model and setup, indexed by image row, checked against the A3 results."""
    reference = pd.read_csv(RESULTS_DIR / f"A3_search_vote_{split}.csv")
    labels = images["label"].to_numpy()
    votes = {}
    for model in sorted(MODELS):
        for name, setup in setups.items():
            evaluated = evaluated_rows(setup, split, rows_by_source)
            image_ids = images.loc[evaluated, "image_id"]
            scores = vote_scores(split, model, name)
            require(
                len(scores) == len(image_ids) and set(scores.index) == set(image_ids),
                f"vote {model} {name}: the query images differ from the evaluated images",
            )
            votes[model, name] = pd.Series(scores.loc[image_ids].to_numpy(), index=evaluated)

            for source in evaluated_sources(setup, split):
                rows = rows_by_source[source]
                stored = reference[
                    (reference["model"] == model)
                    & (reference["setup"] == name)
                    & (reference["k"] == VOTE_K)
                    & (reference["query_source"] == source)
                ]
                require(len(stored) == 1, f"vote {model} {name} {source}: expected one A3 row for k={VOTE_K}")
                stored = stored.iloc[0]
                computed = point_metrics(labels[rows], votes[model, name].loc[rows].to_numpy())
                differing = [
                    metric
                    for metric in VOTE_CHECKED
                    if not (
                        (np.isnan(stored[metric]) and np.isnan(computed[metric]))
                        or abs(stored[metric] - computed[metric]) <= VOTE_TOLERANCE
                    )
                ]
                require(stored["queries"] == len(rows), f"vote {model} {name} {source}: query count differs from A3")
                require(not differing, f"vote {model} {name} {source}: differs from A3 in {', '.join(differing)}")
    return votes


def find_complete_run(runs_dir: Path, name: str, setup_name: str) -> Path | None:
    # The timestamp starts with a digit, so setup ham does not match ham_bcn or ham_pad.
    folders = [
        folder
        for folder in runs_dir.glob(f"SkinLesion_{name}_{setup_name}_[0-9]*")
        if (folder / PREDICTIONS_FILE).exists()
    ]
    require(len(folders) <= 1, f"more than one complete run folder for {name} {setup_name}")
    return folders[0] if folders else None


def run_config(version: dict, split: str, n_trees: int) -> dict:
    return {
        "version": {key: version[key] for key in SERIES_KEYS},
        "settings": version["settings"],
        "seeds": EVALUATION_SEEDS,
        "split": split,
        "n_trees": n_trees if version["classifier"] == RANDOM_FOREST else None,
        "class_weight": TUNING_CLASS_WEIGHT,
        "threshold": THRESHOLD,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


def check_run_config(folder: Path, expected: dict) -> None:
    stored = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    differing = [key for key in CHECKED_CONFIG if stored.get(key) != expected[key]]
    require(not differing, f"{folder.name}: config.json differs in {', '.join(differing)}")


def train_version(
    data: TuningData,
    version: dict,
    config: dict,
    n_trees: int,
    folder: Path,
    predicted: np.ndarray,
    evaluated: np.ndarray,
) -> None:
    """Train one version for every seed; predictions.csv is written last and marks the folder as complete."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(
        json.dumps({**config, "created": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8"
    )
    features = data.features(version)
    train = data.split_rows(version, "train")
    log = [
        f"{folder.name}",
        f"train images {len(train)}, predicted images {len(predicted)}, evaluated images {len(evaluated)}",
    ]
    probabilities = {}
    for seed in EVALUATION_SEEDS:
        pipeline = build_pipeline(
            version["classifier"], TUNING_CLASS_WEIGHT, version["settings"], version["features"], seed, n_trees
        )
        result = fit(pipeline, take(features, train), data.labels[train])
        probabilities[f"probability_seed_{seed}"] = malignant_probability(pipeline, take(features, predicted))
        if seed == EVALUATION_SEEDS[0]:
            joblib.dump(pipeline, folder / f"model_seed{seed}.joblib", compress=3)
        log.append(f"seed {seed}: fit {result['fit_seconds']:.1f} s, converged {result['converged']}")
    (folder / "log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")

    predictions = data.images.loc[predicted, ["image_id", "source", "split", "label"]].assign(
        evaluated=np.isin(predicted, evaluated), **probabilities
    )
    part = folder / f"{PREDICTIONS_FILE}.part"
    predictions.to_csv(part, index=False)
    part.replace(folder / PREDICTIONS_FILE)


def load_predictions(folder: Path, images: pd.DataFrame, evaluated: np.ndarray) -> pd.DataFrame:
    """Probabilities per seed of the evaluated images, indexed by image row."""
    predictions = pd.read_csv(folder / PREDICTIONS_FILE)
    scored = predictions[predictions["evaluated"]]
    require(
        scored["image_id"].tolist() == images.loc[evaluated, "image_id"].tolist(),
        f"{folder.name}: the evaluated images in {PREDICTIONS_FILE} differ from the expected ones",
    )
    columns = [f"probability_seed_{seed}" for seed in EVALUATION_SEEDS]
    return pd.DataFrame(scored[columns].to_numpy(), index=evaluated, columns=columns)


def result_keys(method: str, features: str, model: str, setup: dict, source: str) -> dict:
    return {
        "method": method,
        "features": features,
        "model": model,
        "setup": setup["name"],
        "test_source": source,
        "source_in_training": source in setup["train_sources"],
    }


def evaluate_method(
    keys: dict, truth: np.ndarray, scores: np.ndarray, seeds: list[int | None], weights: np.ndarray
) -> dict:
    """Seed rows, summary rows, seed-averaged bootstrap metrics and mean metrics of one method on one source."""
    points = [point_metrics(truth, score) for score in scores]
    draws = [weighted_metrics(truth, score, weights) for score in scores]
    bootstrap = {metric: np.mean([draw[metric] for draw in draws], axis=0) for metric in METRICS}
    means = {metric: float(np.mean([point[metric] for point in points])) for metric in METRICS}
    summary = []
    for metric in METRICS:
        low, high = np.percentile(bootstrap[metric], CI_PERCENTILES)
        std = float(np.std([point[metric] for point in points], ddof=1)) if len(points) > 1 else None
        summary.append(
            {
                **keys,
                "images": len(truth),
                "metric": metric,
                "mean": means[metric],
                "std": std,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return {
        "seeds": [{**keys, "seed": seed, "images": len(truth), **point} for seed, point in zip(seeds, points)],
        "summary": summary,
        "bootstrap": bootstrap,
        "means": means,
    }


def vote_comparison(keys: dict, images: int, classifier: dict, vote: dict) -> list[dict]:
    rows = []
    for metric in METRICS:
        low, high = np.percentile(classifier["bootstrap"][metric] - vote["bootstrap"][metric], CI_PERCENTILES)
        rows.append(
            {
                **keys,
                "images": images,
                "main_comparison": keys["method"] == LOGISTIC_REGRESSION and keys["features"] == EMBEDDING,
                "metric": metric,
                "classifier": classifier["means"][metric],
                "vote": vote["means"][metric],
                "difference": classifier["means"][metric] - vote["means"][metric],
                "ci_low": low,
                "ci_high": high,
                "ci_excludes_zero": bool(low > 0 or high < 0),
            }
        )
    return rows


def run_evaluate(split: str, n_trees: int) -> None:
    results_dir = EVALUATION_DIRS[split] / "results"
    runs_dir = EVALUATION_DIRS[split] / "runs"
    seeds_path = results_dir / SEEDS_FILE
    require(split != TEST_SPLIT or not seeds_path.exists(), f"{seeds_path} exists: the test set is used only once")

    # 1. Checks
    images = load_images(EVALUATION_SPLITS[split])
    print_counts(images)
    data = TuningData(images)
    setups = data.setups
    versions = load_selected_versions(setups)
    rows_by_source = source_rows(images, split)
    check_units(images, rows_by_source)
    votes = check_votes(images, setups, split, rows_by_source)
    print(f"\nVote check passed: {len(votes)} model and setup combinations match A3 for k={VOTE_K}")

    runs = []
    for version in versions:
        config = run_config(version, split, n_trees)
        folder = find_complete_run(runs_dir, version_name(version), version["setup"])
        if folder is not None:
            check_run_config(folder, config)
        runs.append((version, config, folder))

    # 2. Train and save all versions
    print()
    for position, (version, config, folder) in enumerate(runs, start=1):
        setup = setups[version["setup"]]
        name = f"{version_name(version)} {version['setup']}"
        if folder is not None:
            print(f"{position}/{len(runs)} {name}: complete in {folder.name}", flush=True)
            continue
        evaluated = evaluated_rows(setup, split, rows_by_source)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = runs_dir / f"SkinLesion_{version_name(version)}_{version['setup']}_{stamp}"
        start = time.perf_counter()
        train_version(data, version, config, n_trees, folder, predicted_rows(images, setup, evaluated), evaluated)
        print(f"{position}/{len(runs)} {name}: {time.perf_counter() - start:.0f} s", flush=True)
    folders = [find_complete_run(runs_dir, version_name(version), version["setup"]) for version, _, _ in runs]

    # 3. Metrics from the saved predictions
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = {
        source: bootstrap_weights(images.loc[rows, UNIT_COLUMNS[source]].to_numpy(), rng)
        for source, rows in rows_by_source.items()
    }
    labels = data.labels
    seed_rows, summary_rows, vs_vote_rows = [], [], []
    vote_results = {}
    for name, setup in setups.items():
        train = setup_rows(images, setup, "train")
        most_common = float(labels[train].mean() > 0.5)
        for source in evaluated_sources(setup, split):
            rows = rows_by_source[source]
            keys = result_keys(MOST_COMMON_CLASS, NO_MODEL, NO_MODEL, setup, source)
            score = np.full((1, len(rows)), most_common)
            results = [evaluate_method(keys, labels[rows], score, [None], weights[source])]
            for model in sorted(MODELS):
                keys = result_keys(VOTE, EMBEDDING, model, setup, source)
                score = votes[model, name].loc[rows].to_numpy()[None, :]
                vote_results[model, name, source] = evaluate_method(keys, labels[rows], score, [None], weights[source])
                results.append(vote_results[model, name, source])
            for result in results:
                seed_rows += result["seeds"]
                summary_rows += result["summary"]

    for version, folder in zip(versions, folders):
        setup = setups[version["setup"]]
        probabilities = load_predictions(folder, images, evaluated_rows(setup, split, rows_by_source))
        for source in evaluated_sources(setup, split):
            rows = rows_by_source[source]
            keys = result_keys(version["classifier"], version["features"], version["model"], setup, source)
            scores = probabilities.loc[rows].to_numpy().T
            result = evaluate_method(keys, labels[rows], scores, EVALUATION_SEEDS, weights[source])
            seed_rows += result["seeds"]
            summary_rows += result["summary"]
            if version["features"] != METADATA:
                vote = vote_results[version["model"], version["setup"], source]
                vs_vote_rows += vote_comparison(keys, len(rows), result, vote)

    # 4. Result files
    results_dir.mkdir(parents=True, exist_ok=True)
    seeds = pd.DataFrame(seed_rows)[[*RESULT_KEYS, "seed", "images", *METRICS, *COUNTS]]
    outputs = {seeds_path: seeds, results_dir / SUMMARY_FILE: summary_rows, results_dir / VS_VOTE_FILE: vs_vote_rows}
    for path, rows in outputs.items():
        save_rows(rows, path)

    vs_vote = pd.DataFrame(vs_vote_rows)
    main = vs_vote[vs_vote["main_comparison"] & (vs_vote["metric"] == "balanced_accuracy")]
    shown = [
        "setup", "model", "test_source", "source_in_training", "classifier", "vote", "difference", "ci_low", "ci_high"
    ]
    table = main[shown].rename(
        columns={"classifier": "classifier_balanced_accuracy", "vote": "vote_balanced_accuracy"}
    )
    print("\nMain comparison: balanced accuracy of Logistic Regression on embeddings against the vote")
    print(table.round(4).to_string(index=False))
    print()
    for path in outputs:
        print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()}")
    print(f"Run folders in {runs_dir.relative_to(REPO_ROOT).as_posix()}")


COMMANDS = {"timing": run_timing, "class-weight": run_class_weight, "tune": run_tune}
EVALUATE = "evaluate"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        commands.add_parser(name)
    evaluate = commands.add_parser(EVALUATE)
    evaluate.add_argument("--split", required=True, choices=list(EVALUATION_SPLITS))
    evaluate.add_argument("--trees", type=int, help="number of trees for a quick rehearsal, only with --split val")
    args = parser.parse_args()
    if args.command == EVALUATE and args.trees is not None:
        if args.split == TEST_SPLIT:
            parser.error("--trees is only allowed with --split val")
        if args.trees < 1:
            parser.error("--trees must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    if args.command == EVALUATE:
        run_evaluate(args.split, N_TREES if args.trees is None else args.trees)
    else:
        images = load_images()
        print_counts(images)
        COMMANDS[args.command](images)
    print(f"\nRun time: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
