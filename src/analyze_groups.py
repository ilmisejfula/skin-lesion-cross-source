"""Group analyses of the test results: bootstrap intervals for the precision of the similar-case search and
sensitivity, specificity and balanced accuracy per skin type, age group and sex."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

from build_metadata import REPO_ROOT, examples, require
from classical import (
    BOOTSTRAP_SEED,
    CI_PERCENTILES,
    EMBEDDING,
    EVALUATION_DIRS,
    EVALUATION_SPLITS,
    EXTRA_SETUPS,
    EXTRA_SOURCE,
    LOGISTIC_REGRESSION,
    N_DRAWS,
    PREDICTIONS_FILE,
    RESULTS_DIR,
    SUMMARY_FILE,
    TEST_SPLIT,
    UNIT_COLUMNS,
    VOTE,
    bootstrap_weights,
    load_embeddings,
    load_images,
    load_setups,
    ratio,
    save_rows,
    vote_scores,
    weighted_metrics,
)
from embed import MODELS, SOURCES, VECTORS_DIR
from evaluate_search import (
    ALL_SOURCES,
    PRECISION_KS,
    QDRANT_GRPC_PORT,
    QDRANT_HOST,
    QDRANT_PORT,
    class_shares,
    load_used,
    match_matrix,
    per_query_table,
    search,
    select_queries,
    stored_filter,
)
from load_qdrant import COLLECTION_PREFIX
from plot_search import SEEN_SETUPS, UNSEEN_SETUPS

PRECISION_PATH = RESULTS_DIR / "Analysis_precision_intervals.csv"
PRECISION_DIFFERENCE_PATH = RESULTS_DIR / "Analysis_precision_difference.csv"
FAIRNESS_PATH = RESULTS_DIR / "Analysis_fairness.csv"
FAIRNESS_DIFFERENCE_PATH = RESULTS_DIR / "Analysis_fairness_differences.csv"
RESULT_PATHS = [PRECISION_PATH, PRECISION_DIFFERENCE_PATH, FAIRNESS_PATH, FAIRNESS_DIFFERENCE_PATH]
MARKDOWN_PATH = REPO_ROOT / "cache" / "Analysis_groups_results.md"
RUNS_DIR = EVALUATION_DIRS[TEST_SPLIT] / "runs"

# Query class column and returned class column per search target.
TARGETS = {"diagnosis": ("diagnosis", "diagnoses"), "label": ("benign_malignant", "labels")}
# The precision difference is the first model minus the second.
DIFFERENCE_MODELS = ("panderm", "dinov2")

PROBABILITY_COLUMN = "probability_seed_0"
# vote_scores reads the saved searches of all PAD-UFES-20 images under this name in place of a split.
PAD_SEARCH_NAME = "pad_all"
SEARCH_COLUMNS = ["image_ids", "sources", "diagnoses", "labels", "scores"]
SEARCH_WORKERS = 8

MEASURES = ["sensitivity", "specificity", "balanced_accuracy"]
ALL_IMAGES = "all"
MISSING = "missing"
SKIN_TYPES = {1.0: "I", 2.0: "II", 3.0: "III", 4.0: "IV", 5.0: "V", 6.0: "VI"}
UNKNOWN_SKIN_TYPE = "unknown"
EVALUATED_SKIN_TYPES = ["I", "II", "III"]
AGE_GROUPS = ["under 40", "40 to 59", "60 and over"]
AGE_LIMITS = (40, 60)
SEXES = ["female", "male"]
GROUP_ORDER = {
    "skin_type": [*SKIN_TYPES.values(), UNKNOWN_SKIN_TYPE],
    "age_group": [*AGE_GROUPS, MISSING],
    "sex": [*SEXES, MISSING],
    ALL_IMAGES: [ALL_IMAGES],
}
TEST_GROUPINGS = [ALL_IMAGES, "age_group", "sex"]
COMPARISONS = {
    "skin_type": [("I", "II"), ("III", "II")],
    "age_group": [("under 40", "40 to 59"), ("60 and over", "40 to 59")],
    "sex": [("female", "male")],
}
ALL_SPLITS = "all"


def relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def unit_weights(frame: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap image weights (draws x images) for the rows of frame, drawn per source in SOURCES order as in A4."""
    weights = np.zeros((N_DRAWS, len(frame)))
    for source in SOURCES:
        rows = np.flatnonzero((frame["source"] == source).to_numpy())
        if len(rows) == 0:
            continue
        unit = UNIT_COLUMNS[source]
        units = frame[unit].iloc[rows]
        missing = frame["image_id"].iloc[rows][units.isna().to_numpy()]
        require(missing.empty, f"{source}: {len(missing)} images have no {unit}: {examples(missing)}")
        weights[:, rows] = bootstrap_weights(units.to_numpy(), rng)
    return weights


def interval(draws: np.ndarray) -> dict[str, float | int]:
    """95% percentile interval over the draws that have a value."""
    valid = draws[~np.isnan(draws)]
    low, high = np.percentile(valid, CI_PERCENTILES) if len(valid) else (np.nan, np.nan)
    return {"ci_low": float(low), "ci_high": float(high), "valid_draws": len(valid)}


def query_precision(test: pd.DataFrame, results: pd.DataFrame, stored: pd.DataFrame, target: str) -> pd.DataFrame:
    """Precision@k of every query whose class occurs among the stored lesions, indexed by its row in test."""
    column, returned = TARGETS[target]
    queries = test[test[column].notna()]
    found = results[results["search"] == target]
    require(
        found["query_image_id"].tolist() == queries["image_id"].tolist(),
        f"{target} search: the saved query images differ from the used test images",
    )
    eligible = queries[column].isin(class_shares(stored, column).index).to_numpy()
    matches = match_matrix(found[returned][eligible], queries[column][eligible])
    return pd.DataFrame({k: matches[:, :k].mean(axis=1) for k in PRECISION_KS}, index=queries.index[eligible])


def scope_rows(test: pd.DataFrame, index: pd.Index) -> list[tuple[str, np.ndarray]]:
    sources = test.loc[index, "source"]
    scopes = [(ALL_SOURCES, index.to_numpy())]
    for source in SOURCES:
        in_source = (sources == source).to_numpy()
        if in_source.any():
            scopes.append((source, index[in_source].to_numpy()))
    return scopes


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return ratio(weights @ values, weights.sum(axis=1), np.nan)


def precision_differences(table: pd.DataFrame, draws: dict[tuple, np.ndarray]) -> list[dict]:
    first, second = DIFFERENCE_MODELS
    keys = ["setup", "target", "query_source", "k"]
    points = table.set_index(["model", *keys])["precision"]
    rows = []
    for row in table[table["model"] == first].itertuples(index=False):
        key = (row.setup, row.target, row.query_source, row.k)
        rows.append(
            {
                **dict(zip(keys, key)),
                "queries": row.queries,
                f"{first}_precision": points[(first, *key)],
                f"{second}_precision": points[(second, *key)],
                "difference": points[(first, *key)] - points[(second, *key)],
                **interval(draws[(first, *key)] - draws[(second, *key)]),
            }
        )
    return rows


def compare_precision(table: pd.DataFrame) -> tuple[int, float]:
    reference = pd.read_csv(RESULTS_DIR / f"A3_search_precision_{TEST_SPLIT}.csv")
    keys = ["model", "setup", "target", "query_source", "k"]
    merged = reference[[*keys, "queries", "precision"]].merge(
        table, on=keys, how="outer", suffixes=("_a3", ""), indicator=True
    )
    require((merged["_merge"] == "both").all(), f"the rows differ from A3_search_precision_{TEST_SPLIT}.csv")
    require((merged["queries_a3"] == merged["queries"]).all(), "query counts differ from A3")
    return len(merged), float((merged["precision_a3"] - merged["precision"]).abs().max())


def run_precision() -> None:
    used = load_used()
    test = used[used["split"] == TEST_SPLIT].sort_values(["source", "image_id"], ignore_index=True)
    train = used[used["split"] == "train"]
    setups = load_setups()
    weights = unit_weights(test, np.random.default_rng(BOOTSTRAP_SEED))

    rows, draws = [], {}
    for model in sorted(MODELS):
        for name, setup in setups.items():
            require(
                select_queries(used, setup, TEST_SPLIT)["image_id"].tolist() == test["image_id"].tolist(),
                f"{name}: the test queries differ from the used test images",
            )
            results = pd.read_parquet(VECTORS_DIR / f"search_{TEST_SPLIT}_{model}_{name}.parquet")
            stored = train[train["source"].isin(setup["train_sources"])]
            for target in TARGETS:
                scores = query_precision(test, results, stored, target)
                for scope, rows_in_scope in scope_rows(test, scores.index):
                    scope_weights = weights[:, rows_in_scope]
                    for k in PRECISION_KS:
                        values = scores.loc[rows_in_scope, k].to_numpy()
                        key = (model, name, target, scope, k)
                        draws[key] = weighted_mean(values, scope_weights)
                        rows.append(
                            {
                                **dict(zip(["model", "setup", "target", "query_source", "k"], key)),
                                "queries": len(values),
                                "precision": values.mean(),
                                **interval(draws[key]),
                            }
                        )

    table = pd.DataFrame(rows)
    save_rows(table, PRECISION_PATH)
    save_rows(precision_differences(table, draws), PRECISION_DIFFERENCE_PATH)
    compared, largest = compare_precision(table)
    print(
        f"Compared {compared} precision values with A3_search_precision_{TEST_SPLIT}.csv, "
        f"largest difference {largest:.3g}"
    )
    print(f"Wrote {relative(PRECISION_PATH)}")
    print(f"Wrote {relative(PRECISION_DIFFERENCE_PATH)}")


def skin_type_groups(values: pd.Series) -> pd.Series:
    unknown = set(values.dropna()) - set(SKIN_TYPES)
    require(not unknown, f"unexpected skin_type values: {examples(unknown)}")
    return values.map(SKIN_TYPES).fillna(UNKNOWN_SKIN_TYPE)


def age_groups(ages: pd.Series) -> pd.Series:
    young, old = AGE_LIMITS
    groups = np.select([ages < young, ages < old, ages >= old], AGE_GROUPS, default=MISSING)
    return pd.Series(groups, index=ages.index)


def sex_groups(sexes: pd.Series) -> pd.Series:
    unknown = set(sexes.dropna()) - set(SEXES)
    require(not unknown, f"unexpected sex values: {examples(unknown)}")
    return sexes.astype(object).fillna(MISSING)


def group_table(images: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "skin_type": skin_type_groups(images["skin_type"]),
            "age_group": age_groups(images["age"]),
            "sex": sex_groups(images["sex"]),
            ALL_IMAGES: ALL_IMAGES,
        },
        index=images.index,
    )


def group_counts(frame: pd.DataFrame, mask: np.ndarray, unit: str) -> dict[str, int]:
    part = frame[mask]
    return {
        "benign_images": int((part["label"] == 0).sum()),
        "malignant_images": int((part["label"] == 1).sum()),
        "lesions_or_patients": int(part[unit].nunique()),
    }


def size_table(frame: pd.DataFrame, groups: pd.DataFrame, groupings: list[str], unit: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"grouping": grouping, "group": name, **group_counts(frame, (groups[grouping] == name).to_numpy(), unit)}
            for grouping in groupings
            for name in GROUP_ORDER[grouping]
        ]
    )


def aligned(scores: pd.Series, frame: pd.DataFrame, name: str) -> np.ndarray:
    missing = frame.loc[~frame["image_id"].isin(scores.index), "image_id"]
    require(missing.empty, f"{name}: {len(missing)} images have no score: {examples(missing)}")
    return scores.loc[frame["image_id"]].to_numpy(dtype=float)


def find_lr_run(model: str, setup_name: str) -> Path:
    """The complete test run folder whose config.json names Logistic Regression on embeddings of this model."""
    version = {"features": EMBEDDING, "model": model, "classifier": LOGISTIC_REGRESSION, "setup": setup_name}
    folders = []
    for config_path in RUNS_DIR.glob("*/config.json"):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        complete = (config_path.parent / PREDICTIONS_FILE).exists()
        if config.get("version") == version and config.get("split") == TEST_SPLIT and complete:
            folders.append(config_path.parent)
    require(len(folders) == 1, f"expected one complete test run folder for {version}, found {len(folders)}")
    return folders[0]


def lr_scores(model: str, setup_name: str, frame: pd.DataFrame) -> np.ndarray:
    folder = find_lr_run(model, setup_name)
    saved = pd.read_csv(folder / PREDICTIONS_FILE).set_index("image_id")
    labels = aligned(saved["label"], frame, folder.name)
    require((labels == frame["label"].to_numpy()).all(), f"{folder.name}: saved labels differ from the metadata")
    return aligned(saved[PROBABILITY_COLUMN], frame, folder.name)


def group_metrics(truth: np.ndarray, score: np.ndarray, weights: np.ndarray) -> dict[str, tuple[float, np.ndarray]]:
    """Point value and bootstrap draws of each measure; a group without images has missing values."""
    if len(truth) == 0:
        return {measure: (np.nan, np.full(N_DRAWS, np.nan)) for measure in MEASURES}
    point = weighted_metrics(truth, score, np.ones((1, len(truth))))
    draws = weighted_metrics(truth, score, weights)
    return {measure: (float(point[measure][0]), draws[measure]) for measure in MEASURES}


def evaluate_grouping(
    keys: dict, frame: pd.DataFrame, groups: pd.Series, names: list[str], score: np.ndarray, weights: np.ndarray
) -> tuple[list[dict], dict[str, dict]]:
    unit = UNIT_COLUMNS[keys["test_source"]]
    truth = frame["label"].to_numpy()
    rows, results = [], {}
    for name in names:
        mask = (groups == name).to_numpy()
        results[name] = group_metrics(truth[mask], score[mask], weights[:, mask])
        row = {**keys, "group": name, **group_counts(frame, mask, unit)}
        for measure, (point, draws) in results[name].items():
            spread = interval(draws)
            row |= {
                measure: point,
                f"{measure}_ci_low": spread["ci_low"],
                f"{measure}_ci_high": spread["ci_high"],
                f"{measure}_valid_draws": spread["valid_draws"],
            }
        rows.append(row)
    return rows, results


def group_differences(keys: dict, results: dict[str, dict]) -> list[dict]:
    rows = []
    for group, reference in COMPARISONS.get(keys["grouping"], []):
        for measure in MEASURES:
            group_value, group_draws = results[group][measure]
            reference_value, reference_draws = results[reference][measure]
            rows.append(
                {
                    **keys,
                    "comparison": f"{group} minus {reference}",
                    "measure": measure,
                    "group_value": group_value,
                    "reference_value": reference_value,
                    "difference": group_value - reference_value,
                    **interval(group_draws - reference_draws),
                }
            )
    return rows


def qdrant_client() -> QdrantClient:
    # Replies uncompressed, because grpcio sometimes returns a compressed reply without unpacking it (grpc issue 44267).
    return QdrantClient(
        host=QDRANT_HOST,
        port=QDRANT_PORT,
        grpc_port=QDRANT_GRPC_PORT,
        prefer_grpc=True,
        grpc_options={"grpc.compression_enabled_algorithms_bitset": 1},
    )


def search_pad(
    client: QdrantClient, pool: ThreadPoolExecutor, model: str, setup: dict, queries: pd.DataFrame, vectors: np.ndarray
) -> pd.DataFrame:
    """Label search for the PAD-UFES-20 queries, saved in the format of the A3 search files."""
    run = partial(search, client, f"{COLLECTION_PREFIX}{model}", stored_filter(setup["train_sources"], True))
    found = pd.DataFrame(list(pool.map(run, zip(queries["image_id"], vectors))), index=queries.index)
    table = per_query_table(queries, {"label": found})
    path = VECTORS_DIR / f"search_{PAD_SEARCH_NAME}_{model}_{setup['name']}.parquet"
    part = path.with_name(f"{path.name}.part")
    table.to_parquet(part, index=False)
    part.replace(path)
    return table


def count_search_differences(
    table: pd.DataFrame, queries: pd.DataFrame, model: str, setup_name: str
) -> tuple[int, int]:
    """Test queries compared with the saved A3 label search, and how many of them differ in any returned value."""
    saved = pd.read_parquet(VECTORS_DIR / f"search_{TEST_SPLIT}_{model}_{setup_name}.parquet")
    saved = saved[saved["search"] == "label"].set_index("query_image_id")
    test_ids = queries.loc[queries["split"] == TEST_SPLIT, "image_id"]
    missing = test_ids[~test_ids.isin(saved.index)]
    require(missing.empty, f"{model} {setup_name}: {len(missing)} test queries are not in the A3 search file")
    new = table.set_index("query_image_id")
    differing = sum(
        any(not np.array_equal(new.at[image_id, column], saved.at[image_id, column]) for column in SEARCH_COLUMNS)
        for image_id in test_ids
    )
    return len(test_ids), differing


def skin_type_analysis(images: pd.DataFrame, groups: pd.DataFrame, setups: dict[str, dict]) -> tuple[list, list]:
    """Labelled PAD-UFES-20 images of all splits, for the setups without PAD-UFES-20 in training."""
    pad_rows = (images["source"] == EXTRA_SOURCE).to_numpy()
    pad = images[pad_rows].reset_index(drop=True)
    pad_groups = groups[pad_rows].reset_index(drop=True)
    sizes = size_table(pad, pad_groups, ["skin_type"], UNIT_COLUMNS[EXTRA_SOURCE])
    print(f"\nGroup sizes, {EXTRA_SOURCE}, labelled images of all splits")
    print(sizes.assign(evaluated=sizes["group"].isin(EVALUATED_SKIN_TYPES)).to_string(index=False))

    evaluated = pad_groups["skin_type"].isin(EVALUATED_SKIN_TYPES).to_numpy()
    frame = pad[evaluated].reset_index(drop=True)
    skin_types = pad_groups.loc[evaluated, "skin_type"].reset_index(drop=True)
    # A generator of its own with the same seed, so these draws do not depend on the test draws.
    weights = unit_weights(frame, np.random.default_rng(BOOTSTRAP_SEED))

    rows, differences = [], []
    client = qdrant_client()
    print("\nSearch check against the saved A3 test results")
    with ThreadPoolExecutor(max_workers=SEARCH_WORKERS) as pool:
        for model in sorted(MODELS):
            vectors = load_embeddings(model, frame)
            for setup_name in EXTRA_SETUPS:
                setup = setups[setup_name]
                table = search_pad(client, pool, model, setup, frame, vectors)
                compared, differing = count_search_differences(table, frame, model, setup_name)
                print(f"{model} {setup_name}: {compared} test queries compared, {differing} differ", flush=True)
                scores = {
                    LOGISTIC_REGRESSION: lr_scores(model, setup_name, frame),
                    VOTE: aligned(vote_scores(PAD_SEARCH_NAME, model, setup_name), frame, f"vote {model} {setup_name}"),
                }
                for method, score in scores.items():
                    keys = {
                        "method": method,
                        "model": model,
                        "setup": setup_name,
                        "test_source": EXTRA_SOURCE,
                        "source_in_training": EXTRA_SOURCE in setup["train_sources"],
                        "split": ALL_SPLITS,
                        "grouping": "skin_type",
                    }
                    group_rows, results = evaluate_grouping(
                        keys, frame, skin_types, EVALUATED_SKIN_TYPES, score, weights
                    )
                    rows += group_rows
                    differences += group_differences(keys, results)
    return rows, differences


def test_group_analysis(images: pd.DataFrame, groups: pd.DataFrame, setups: dict[str, dict]) -> tuple[list, list]:
    """Labelled test images per source, for the setup with the source in training and the setup without it."""
    test_rows = (images["split"] == TEST_SPLIT).to_numpy()
    test = images[test_rows].reset_index(drop=True)
    test_groups = groups[test_rows].reset_index(drop=True)
    weights = unit_weights(test, np.random.default_rng(BOOTSTRAP_SEED))

    rows, differences = [], []
    for source in SOURCES:
        source_rows = np.flatnonzero((test["source"] == source).to_numpy())
        frame = test.iloc[source_rows].reset_index(drop=True)
        frame_groups = test_groups.iloc[source_rows].reset_index(drop=True)
        print(f"\nGroup sizes, {source}, labelled test images")
        print(size_table(frame, frame_groups, TEST_GROUPINGS, UNIT_COLUMNS[source]).to_string(index=False))

        for setup_name in [SEEN_SETUPS[source], UNSEEN_SETUPS[source]]:
            setup = setups[setup_name]
            for model in sorted(MODELS):
                scores = {
                    LOGISTIC_REGRESSION: lr_scores(model, setup_name, frame),
                    VOTE: aligned(vote_scores(TEST_SPLIT, model, setup_name), frame, f"vote {model} {setup_name}"),
                }
                for method, score in scores.items():
                    for grouping in TEST_GROUPINGS:
                        keys = {
                            "method": method,
                            "model": model,
                            "setup": setup_name,
                            "test_source": source,
                            "source_in_training": source in setup["train_sources"],
                            "split": TEST_SPLIT,
                            "grouping": grouping,
                        }
                        group_rows, results = evaluate_grouping(
                            keys, frame, frame_groups[grouping], GROUP_ORDER[grouping], score, weights[:, source_rows]
                        )
                        rows += group_rows
                        differences += group_differences(keys, results)
    return rows, differences


def compare_with_a4(table: pd.DataFrame) -> tuple[int, float]:
    """Balanced accuracy of all test images against A4_test_summary.csv (Logistic Regression and the vote)."""
    summary = pd.read_csv(RESULTS_DIR / SUMMARY_FILE, keep_default_na=False, na_values=[""])
    keys = ["method", "model", "setup", "test_source"]
    summary = summary[
        (summary["metric"] == "balanced_accuracy")
        & (summary["features"] == EMBEDDING)
        & summary["method"].isin([LOGISTIC_REGRESSION, VOTE])
    ]
    overall = table[(table["grouping"] == ALL_IMAGES) & (table["split"] == TEST_SPLIT)]
    merged = overall.merge(summary[[*keys, "images", "mean"]], on=keys, how="left", validate="one_to_one")
    require(merged["mean"].notna().all(), f"some rows of all test images have no row in {SUMMARY_FILE}")
    require(
        (merged["images"] == merged["benign_images"] + merged["malignant_images"]).all(),
        f"image counts differ from {SUMMARY_FILE}",
    )
    return len(merged), float((merged["balanced_accuracy"] - merged["mean"]).abs().max())


def run_fairness() -> None:
    images = load_images(EVALUATION_SPLITS[TEST_SPLIT])
    setups = load_setups()
    groups = group_table(images)
    skin_rows, skin_differences = skin_type_analysis(images, groups, setups)
    test_rows, test_differences = test_group_analysis(images, groups, setups)

    table = pd.DataFrame(skin_rows + test_rows)
    save_rows(table, FAIRNESS_PATH)
    save_rows(skin_differences + test_differences, FAIRNESS_DIFFERENCE_PATH)
    compared, largest = compare_with_a4(table)
    print(
        f"\nCompared {compared} balanced accuracies of all test images with {SUMMARY_FILE} "
        f"(Logistic Regression and vote), largest difference {largest:.3g}"
    )
    print(f"Wrote {relative(FAIRNESS_PATH)}")
    print(f"Wrote {relative(FAIRNESS_DIFFERENCE_PATH)}")


def write_markdown() -> None:
    sections = ["# Group analyses\n"]
    for path in RESULT_PATHS:
        if not path.exists():
            continue
        table = pd.read_csv(path, keep_default_na=False, na_values=[""])
        csv_text = table.to_csv(index=False, float_format="%.4f", lineterminator="\n")
        sections.append(f"## {relative(path)}\n\nRows: {len(table)}\n\n```csv\n{csv_text}```\n")
    MARKDOWN_PATH.write_text("\n".join(sections), encoding="utf-8", newline="\n")
    print(f"Wrote {relative(MARKDOWN_PATH)}")


COMMANDS = {"precision": run_precision, "fairness": run_fairness}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(COMMANDS))
    return parser.parse_args()


def main() -> None:
    COMMANDS[parse_args().command]()
    write_markdown()


if __name__ == "__main__":
    main()
