"""Compare similar-case search with and without metadata filters on the same queries."""

import argparse
import json
import time
from functools import partial

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models

from build_metadata import REPO_ROOT, require
from embed import MODELS
from evaluate_search import (
    RESULTS_DIR,
    SETUPS_PATH,
    Searcher,
    load_used,
    match_matrix,
    scopes,
    select_queries,
    stored_filter,
)
from load_qdrant import COLLECTION_PREFIX, SAMPLE_SEED, training_vectors

RESULTS_PER_QUERY = 10
K = 5
AGE_WINDOW = 10
PAD_SOURCE = "pad_ufes_20"
FILTER_FIELDS = {
    "site": ["site"],
    "age": ["age"],
    "site_age": ["site", "age"],
    "sex": ["sex"],
}
# Filters used only for setups and query sources without pad_ufes_20.
FILTERS_WITHOUT_PAD = {"sex"}
TARGETS = {"diagnosis": ("diagnosis", "diagnoses"), "label": ("benign_malignant", "labels")}
OUTPUT_COLUMNS = [
    "model",
    "setup",
    "query_source",
    "filter",
    "target",
    "queries",
    "left_out",
    "precision_at_5_without",
    "precision_at_5_with",
    "precision_difference",
    "macro_precision_at_5_without",
    "macro_precision_at_5_with",
    "macro_precision_difference",
]


def grouped_search(client: QdrantClient, collection: str, query_filter: models.Filter, vector: np.ndarray) -> dict | None:
    """Return the classes of the RESULTS_PER_QUERY most similar lesions, or None if fewer are found."""
    response = client.query_points_groups(
        collection,
        query=vector.tolist(),
        group_by="lesion_id",
        group_size=1,
        limit=RESULTS_PER_QUERY,
        query_filter=query_filter,
        search_params=models.SearchParams(exact=True),
        with_payload=["diagnosis", "benign_malignant"],
    )
    hits = [group.hits[0] for group in response.groups]
    if len(hits) < RESULTS_PER_QUERY:
        return None
    return {
        "diagnoses": [hit.payload["diagnosis"] for hit in hits],
        "labels": [hit.payload.get("benign_malignant") for hit in hits],
    }


def run_searches(searcher: Searcher, collection: str, filters: list[models.Filter], vectors: np.ndarray) -> list:
    return list(searcher.pool.map(partial(grouped_search, searcher.client, collection), filters, vectors))


def field_condition(field: str, query: pd.Series) -> models.FieldCondition:
    if field == "age":
        age = float(query["age"])
        return models.FieldCondition(key="age", range=models.Range(gte=age - AGE_WINDOW, lte=age + AGE_WINDOW))
    return models.FieldCondition(key=field, match=models.MatchValue(value=query[field]))


def with_conditions(base: models.Filter, fields: list[str], query: pd.Series) -> models.Filter:
    return models.Filter(must=[*base.must, *(field_condition(field, query) for field in fields)])


def precision_at_k(results: list[dict], returned_key: str, classes: pd.Series) -> pd.Series:
    if classes.empty:
        return pd.Series(dtype=float)
    returned = pd.Series([result[returned_key] for result in results], index=classes.index)
    return pd.Series(match_matrix(returned, classes)[:, :K].mean(axis=1), index=classes.index)


def comparison_rows(frame: pd.DataFrame) -> list[dict]:
    """Compare precision@K without and with the filter on the queries kept for that filter."""
    rows = []
    for scope, part in scopes(frame):
        kept = part[part["kept"]]
        by_class = kept.groupby("class")
        row = {
            "query_source": scope,
            "queries": len(kept),
            "left_out": int((~part["kept"]).sum()),
            "precision_at_5_without": kept["without"].mean(),
            "precision_at_5_with": kept["with"].mean(),
            "macro_precision_at_5_without": by_class["without"].mean().mean(),
            "macro_precision_at_5_with": by_class["with"].mean().mean(),
        }
        row["precision_difference"] = row["precision_at_5_with"] - row["precision_at_5_without"]
        row["macro_precision_difference"] = row["macro_precision_at_5_with"] - row["macro_precision_at_5_without"]
        rows.append(row)
    return rows


def compare_filter(
    searcher: Searcher,
    collection: str,
    base: models.Filter,
    fields: list[str],
    candidates: pd.DataFrame,
    vectors: np.ndarray,
    target: str,
    without: pd.Series,
) -> list[dict]:
    """Search the candidates whose fields are known with the filter; the others count as left out."""
    column, returned_key = TARGETS[target]
    searchable = candidates[candidates[fields].notna().all(axis=1)]
    filters = [with_conditions(base, fields, query) for _, query in searchable.iterrows()]
    results = run_searches(searcher, collection, filters, vectors[searchable.index])

    kept = searchable.loc[np.array([result is not None for result in results], dtype=bool)]
    frame = pd.DataFrame(
        {
            "query_source": candidates["source"],
            "class": candidates[column],
            "kept": candidates.index.isin(kept.index),
            "without": without[candidates.index],
            "with": precision_at_k([r for r in results if r is not None], returned_key, kept[column]),
        }
    )
    return comparison_rows(frame)


def evaluate_setup(searcher: Searcher, model: str, setup: dict, queries: pd.DataFrame, train: pd.DataFrame) -> list:
    collection = f"{COLLECTION_PREFIX}{model}"
    vectors = training_vectors(model, queries)
    stored = train[train["source"].isin(setup["train_sources"])]
    rows = []
    for target, (column, returned_key) in TARGETS.items():
        base = stored_filter(setup["train_sources"], labelled_only=target == "label")
        # Queries whose class is missing or absent from the stored set are not evaluated.
        target_queries = queries[queries[column].isin(set(stored[column].dropna()))]
        unfiltered = run_searches(searcher, collection, [base] * len(target_queries), vectors[target_queries.index])
        require(all(result is not None for result in unfiltered), f"{collection}: an unfiltered search found too few lesions")
        without = precision_at_k(unfiltered, returned_key, target_queries[column])

        for name, fields in FILTER_FIELDS.items():
            candidates = target_queries
            if name in FILTERS_WITHOUT_PAD:
                if PAD_SOURCE in setup["train_sources"]:
                    continue
                candidates = candidates[candidates["source"] != PAD_SOURCE]
            comparison = compare_filter(searcher, collection, base, fields, candidates, vectors, target, without)
            rows += [{"filter": name, "target": target} | row for row in comparison]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--model", default="all", choices=[*sorted(MODELS), "all"])
    parser.add_argument("--workers", type=int, default=8, help="number of search threads")
    parser.add_argument("--limit", type=int, help="search this many random queries per setup, for timing only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    setups = json.loads(SETUPS_PATH.read_text(encoding="utf-8"))
    used = load_used()
    train = used[used["split"] == "train"]

    rows = []
    with Searcher(args.workers) as searcher:
        for model in sorted(MODELS) if args.model == "all" else [args.model]:
            for setup in setups:
                queries = select_queries(used, setup, args.split)
                if args.limit is not None:
                    queries = queries.sample(
                        n=min(args.limit, len(queries)), random_state=SAMPLE_SEED, ignore_index=True
                    )
                setup_start = time.perf_counter()
                setup_rows = evaluate_setup(searcher, model, setup, queries, train)
                seconds = time.perf_counter() - setup_start
                print(f"{model} {setup['name']}: {len(queries)} queries in {seconds:.1f} s", flush=True)
                rows += [{"model": model, "setup": setup["name"]} | row for row in setup_rows]

    if args.limit is None:
        table = pd.DataFrame(rows)[OUTPUT_COLUMNS]
        path = RESULTS_DIR / f"A3_search_filters_{args.split}.csv"
        table.to_csv(path, index=False)
        print("\nAll query sources")
        print(table[table["query_source"] == "all"].round(4).to_string(index=False))
        print(f"\nWrote {path.relative_to(REPO_ROOT).as_posix()}")
    print(f"\nRun time: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
