"""Evaluate similar-case search (RQ1): retrieve the most similar training lesions from Qdrant for each query."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models
from sklearn.metrics import f1_score, roc_auc_score

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import REPO_ROOT, require
from embed import MODELS, VECTORS_DIR
from load_qdrant import COLLECTION_PREFIX, SAMPLE_SEED, training_vectors

SETUPS_PATH = REPO_ROOT / "configs" / "setups.json"
RESULTS_DIR = REPO_ROOT / "results"

PRECISION_KS = [1, 5, 10]
VOTE_KS = [1, 5, 11, 21]
RESULTS_PER_QUERY = max(VOTE_KS)
LABELS = ["benign", "malignant"]
RETURNED_FIELDS = ["image_id", "source", "diagnosis", "benign_malignant"]
ALL_SOURCES = "all"
# gRPC keeps one connection open; the REST client opens a new one per request on localhost.
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_GRPC_PORT = 6334


def load_used() -> pd.DataFrame:
    table = pd.read_parquet(METADATA_PATH)
    return table[table["exclude_reason"].isna()]


def select_queries(used: pd.DataFrame, setup: dict, split: str) -> pd.DataFrame:
    """Val queries come from the training sources of the setup, test queries from all sources."""
    sources = setup["train_sources"] if split == "val" else setup["test_sources"]
    queries = used[(used["split"] == split) & used["source"].isin(sources)]
    return queries.sort_values(["source", "image_id"], ignore_index=True)


def stored_filter(sources: list[str], labelled_only: bool) -> models.Filter:
    conditions = [models.FieldCondition(key="source", match=models.MatchAny(any=sources))]
    if labelled_only:
        conditions.append(models.FieldCondition(key="benign_malignant", match=models.MatchAny(any=LABELS)))
    return models.Filter(must=conditions)


def search(client: QdrantClient, collection: str, query_filter: models.Filter, query: tuple[str, np.ndarray]) -> dict:
    """Return the best image of each of the RESULTS_PER_QUERY most similar lesions, as lists in rank order."""
    image_id, vector = query
    response = client.query_points_groups(
        collection,
        query=vector.tolist(),
        group_by="lesion_id",
        group_size=1,
        limit=RESULTS_PER_QUERY,
        query_filter=query_filter,
        search_params=models.SearchParams(exact=True),
        with_payload=RETURNED_FIELDS,
    )
    hits = [group.hits[0] for group in response.groups]
    require(len(hits) == RESULTS_PER_QUERY, f"{collection}: query {image_id} returned {len(hits)} lesions")
    return {
        "image_ids": [hit.payload["image_id"] for hit in hits],
        "sources": [hit.payload["source"] for hit in hits],
        "diagnoses": [hit.payload["diagnosis"] for hit in hits],
        "labels": [hit.payload.get("benign_malignant") for hit in hits],
        "scores": [hit.score for hit in hits],
    }


class Searcher:
    """One thread pool and one shared gRPC client for the whole run."""

    def __init__(self, workers: int) -> None:
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, grpc_port=QDRANT_GRPC_PORT, prefer_grpc=True)

    def __enter__(self) -> "Searcher":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.pool.shutdown()

    def run(
        self, collection: str, query_filter: models.Filter, queries: pd.DataFrame, vectors: np.ndarray
    ) -> pd.DataFrame:
        search_query = partial(search, self.client, collection, query_filter)
        results = list(self.pool.map(search_query, zip(queries["image_id"], vectors)))
        return pd.DataFrame(results, index=queries.index)


def search_setup(
    searcher: Searcher, model: str, setup: dict, queries: pd.DataFrame, vectors: np.ndarray
) -> dict[str, pd.DataFrame]:
    """Run the diagnosis search for all queries and the label search for the queries with a label."""
    collection = f"{COLLECTION_PREFIX}{model}"
    labelled = queries["benign_malignant"].notna().to_numpy()
    return {
        "diagnosis": searcher.run(collection, stored_filter(setup["train_sources"], False), queries, vectors),
        "label": searcher.run(
            collection, stored_filter(setup["train_sources"], True), queries[labelled], vectors[labelled]
        ),
    }


def class_shares(stored: pd.DataFrame, column: str) -> pd.Series:
    """Share of stored lesions per class: the chance of a random stored lesion having that class."""
    lesions = stored.dropna(subset=[column]).drop_duplicates("lesion_id")
    return lesions[column].value_counts(normalize=True)


def match_matrix(returned: pd.Series, classes: pd.Series) -> np.ndarray:
    return np.array([np.asarray(row, dtype=object) == value for row, value in zip(returned, classes)], dtype=bool)


def scopes(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    return [(ALL_SOURCES, frame), *frame.groupby("query_source")]


def precision_rows(target: str, queries: pd.DataFrame, classes: pd.Series, returned: pd.Series, shares: pd.Series) -> list[dict]:
    """Precision@k against the query class, as a mean over queries and as a macro mean over classes."""
    eligible = classes.isin(shares.index).to_numpy()
    matches = match_matrix(returned[eligible], classes[eligible])
    scores = pd.DataFrame(
        {
            "query_source": queries.loc[eligible, "source"].to_numpy(),
            "class": classes[eligible].to_numpy(),
            "chance": classes[eligible].map(shares).to_numpy(),
            **{f"p{k}": matches[:, :k].mean(axis=1) for k in PRECISION_KS},
        }
    )
    left_out = queries.loc[~eligible, "source"].value_counts()

    rows = []
    for scope, part in scopes(scores):
        by_class = part.groupby("class")
        for k in PRECISION_KS:
            rows.append(
                {
                    "target": target,
                    "query_source": scope,
                    "k": k,
                    "queries": len(part),
                    "left_out": int(left_out.sum() if scope == ALL_SOURCES else left_out.get(scope, 0)),
                    "precision": part[f"p{k}"].mean(),
                    "macro_precision": by_class[f"p{k}"].mean().mean(),
                    "chance": part["chance"].mean(),
                    "macro_chance": by_class["chance"].mean().mean(),
                }
            )
    return rows


def vote_metrics(truth: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Metrics of the majority vote: malignant if more than half of the lesions are malignant."""
    prediction = score > 0.5
    positives, negatives = truth.sum(), (~truth).sum()
    sensitivity = (prediction & truth).sum() / positives if positives else np.nan
    specificity = (~prediction & ~truth).sum() / negatives if negatives else np.nan
    both_classes = positives > 0 and negatives > 0
    return {
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "macro_f1": f1_score(truth, prediction, average="macro", labels=[False, True], zero_division=0),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": roc_auc_score(truth, score) if both_classes else np.nan,
    }


def vote_rows(queries: pd.DataFrame, results: pd.DataFrame) -> list[dict]:
    labelled = queries.loc[results.index]
    malignant = match_matrix(results["labels"], pd.Series("malignant", index=results.index))
    frame = pd.DataFrame(
        {
            "query_source": labelled["source"].to_numpy(),
            "truth": (labelled["benign_malignant"] == "malignant").to_numpy(),
            **{f"share{k}": malignant[:, :k].mean(axis=1) for k in VOTE_KS},
        }
    )
    rows = []
    for scope, part in scopes(frame):
        truth = part["truth"].to_numpy(dtype=bool)
        for k in VOTE_KS:
            metrics = vote_metrics(truth, part[f"share{k}"].to_numpy())
            rows.append({"query_source": scope, "k": k, "queries": len(part), **metrics})
    return rows


def evaluate(queries: pd.DataFrame, results: dict[str, pd.DataFrame], stored: pd.DataFrame) -> tuple[list, list]:
    diagnosis = results["diagnosis"]
    label = results["label"]
    precision = [
        *precision_rows(
            "diagnosis", queries, queries["diagnosis"], diagnosis["diagnoses"], class_shares(stored, "diagnosis")
        ),
        *precision_rows(
            "label",
            queries.loc[label.index],
            queries.loc[label.index, "benign_malignant"],
            label["labels"],
            class_shares(stored, "benign_malignant"),
        ),
    ]
    return precision, vote_rows(queries, label)


def per_query_table(queries: pd.DataFrame, results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    for search_type, frame in results.items():
        details = queries.loc[frame.index, ["source", "image_id"]].rename(
            columns={"source": "query_source", "image_id": "query_image_id"}
        )
        parts.append(pd.concat([details, frame], axis=1).assign(search=search_type))
    table = pd.concat(parts, ignore_index=True)
    return table[["search", "query_source", "query_image_id", "image_ids", "sources", "diagnoses", "labels", "scores"]]


def print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(table.round(4).to_string(index=False))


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

    precision, votes = [], []
    with Searcher(args.workers) as searcher:
        for model in sorted(MODELS) if args.model == "all" else [args.model]:
            for setup in setups:
                queries = select_queries(used, setup, args.split)
                if args.limit is not None:
                    queries = queries.sample(
                        n=min(args.limit, len(queries)), random_state=SAMPLE_SEED, ignore_index=True
                    )
                vectors = training_vectors(model, queries)

                setup_start = time.perf_counter()
                results = search_setup(searcher, model, setup, queries, vectors)
                seconds = time.perf_counter() - setup_start
                print(f"{model} {setup['name']}: {len(queries)} queries in {seconds:.1f} s", flush=True)
                if args.limit is not None:
                    continue

                stored = train[train["source"].isin(setup["train_sources"])]
                setup_precision, setup_votes = evaluate(queries, results, stored)
                keys = {"model": model, "setup": setup["name"]}
                precision += [keys | row for row in setup_precision]
                votes += [keys | row for row in setup_votes]
                per_query_table(queries, results).to_parquet(
                    VECTORS_DIR / f"search_{args.split}_{model}_{setup['name']}.parquet", index=False
                )

    if args.limit is None:
        precision_table, vote_table = pd.DataFrame(precision), pd.DataFrame(votes)
        precision_table.to_csv(RESULTS_DIR / f"A3_search_precision_{args.split}.csv", index=False)
        vote_table.to_csv(RESULTS_DIR / f"A3_search_vote_{args.split}.csv", index=False)
        print_table("Precision", precision_table)
        print_table("Majority vote", vote_table)
    print(f"\nRun time: {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
