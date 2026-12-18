"""Train classical benign versus malignant classifiers (RQ2) on the image embeddings: fit timing, class weight and tuning."""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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


def load_images() -> pd.DataFrame:
    """Labelled train and val images that are used; test images are dropped first."""
    table = pd.read_parquet(METADATA_PATH)
    table = table[~table["split"].isin(["test"])]
    images = table[
        table["exclude_reason"].isna() & table["split"].isin(SPLITS) & table["benign_malignant"].isin(LABELS)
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


def build_model(classifier: str, class_weight: str | None, settings: dict) -> LogisticRegression | RandomForestClassifier:
    if classifier == LOGISTIC_REGRESSION:
        return LogisticRegression(
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=MAX_ITER,
            class_weight=class_weight,
            random_state=SEED,
            **settings,
        )
    return RandomForestClassifier(
        n_estimators=N_TREES,
        max_depth=None,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=SEED,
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


def build_pipeline(classifier: str, class_weight: str | None, settings: dict, features: str = EMBEDDING) -> Pipeline:
    if features != EMBEDDING:
        steps = [("preprocess", metadata_preprocessor(classifier, features))]
    elif classifier == LOGISTIC_REGRESSION:
        steps = [("scaler", StandardScaler())]
    else:
        steps = []
    return Pipeline([*steps, ("classifier", build_model(classifier, class_weight, settings))])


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


COMMANDS = {"timing": run_timing, "class-weight": run_class_weight, "tune": run_tune}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(COMMANDS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    images = load_images()
    print_counts(images)
    COMMANDS[args.command](images)
    print(f"\nRun time: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
