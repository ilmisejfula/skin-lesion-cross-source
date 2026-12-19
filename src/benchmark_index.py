"""Benchmark HNSW indexes on a separate Qdrant test server; the demo server is only read by check."""

import argparse
import json
import subprocess
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models

from build_metadata import REPO_ROOT, require
from embed import EMBEDDING_DIM, MODELS, VECTORS_DIR
from evaluate_search import (
    ALL_SOURCES,
    LABELS,
    PRECISION_KS,
    QDRANT_GRPC_PORT,
    QDRANT_HOST,
    QDRANT_PORT,
    RESULTS_DIR,
    SETUPS_PATH,
    class_shares,
    load_used,
    precision_rows,
    select_queries,
    stored_filter,
)
from load_qdrant import COLLECTION_PREFIX, SAMPLE_SEED, check_counts, load_training, training_vectors, upload

TEST_PORT = 6343
TEST_GRPC_PORT = 6344
TELEMETRY_URL = f"http://{QDRANT_HOST}:{TEST_PORT}/telemetry?details_level=10"
CONTAINER = "qdrant-benchmark"
STORAGE_DIR = "/qdrant/storage/collections"
# collection / shard / segments / segment / segment subfolder
STORAGE_DEPTH = 4

EXPECTED_STORED = 18018
EXPECTED_QUERIES = 5939
PAYLOAD_INDEXES = ["source", "benign_malignant", "lesion_id"]
FULL_SCAN_THRESHOLD = 10
POLL_SECONDS = 0.05
STABLE_POLLS = 20
INDEX_TIMEOUT_SECONDS = 600

QUERY_SAMPLE = 200
TOP_K = 10
WARMUP_QUERIES = 20
GROUP_BY = "lesion_id"
EXACT = "exact"
HNSW_EFS = [16, 32, 64, 128, 256]
CHECK_HNSW_EFS = [16, 128]
GROUP_HNSW_EF = 128
TELEMETRY_HNSW_EF = 16
TELEMETRY_TERMS = ("hnsw", "plain", "exact")
CHECK = {"model": "dinov2", "m": 16, "ef_construct": 100, "name": "check_dinov2_m16_efc100"}

M_VALUES = [4, 8, 16, 32]
EF_CONSTRUCTS = [32, 100, 400]
REPEATED = (16, 100)
REPEATS = [1, 2, 3]
BUILD_SEED = 0
LATENCY_QUERIES = 1000
LATENCY_WARMUP = 100
LATENCY_ROUNDS = [1, 2, 3]
WORKERS = 8

PLAIN = "plain"
DIAGNOSIS = "diagnosis"
LABEL = "label"
RAW_COLUMNS = ["setting", "search", "query_image_id", "point_ids", "lesion_ids", "diagnoses", "labels"]
RESULT_FIELDS = ["diagnosis", "benign_malignant"]
RECALL_COLUMNS = {PLAIN: "plain_recall", DIAGNOSIS: "diagnosis_lesion_recall", LABEL: "label_lesion_recall"}
# Search: (query class column, returned class column).
PRECISION_TARGETS = {DIAGNOSIS: ("diagnosis", "diagnoses"), LABEL: ("benign_malignant", "labels")}
LABEL_FILTER = models.Filter(must=[models.FieldCondition(key="benign_malignant", match=models.MatchAny(any=LABELS))])

RAW_DIR = VECTORS_DIR / "benchmark"
BUILD_PATH = RESULTS_DIR / "Analysis_index_build.csv"
QUALITY_PATH = RESULTS_DIR / "Analysis_index_quality.csv"
FILTERS_PATH = RESULTS_DIR / "Analysis_index_filters.csv"
LATENCY_PATH = RESULTS_DIR / "Analysis_index_latency.csv"
A3_PRECISION_PATH = RESULTS_DIR / "A3_search_precision_val.csv"


def test_client() -> QdrantClient:
    # Replies uncompressed, because grpcio sometimes returns a compressed reply without unpacking it (grpc issue 44267).
    return QdrantClient(
        host=QDRANT_HOST,
        port=TEST_PORT,
        grpc_port=TEST_GRPC_PORT,
        prefer_grpc=True,
        grpc_options={"grpc.compression_enabled_algorithms_bitset": 1},
    )


def demo_client() -> QdrantClient:
    """Client for the demo server, used only to read collection info."""
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, grpc_port=QDRANT_GRPC_PORT, prefer_grpc=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stored train images of all sources and validation queries; test images are never queries."""
    train = load_training()
    require(len(train) == EXPECTED_STORED, f"{len(train)} stored images, expected {EXPECTED_STORED}")
    used = load_used()
    queries = used[used["split"] == "val"].sort_values(["source", "image_id"], ignore_index=True)
    require(len(queries) == EXPECTED_QUERIES, f"{len(queries)} validation queries, expected {EXPECTED_QUERIES}")
    return train, queries


def search_params(setting: str) -> models.SearchParams:
    if setting == EXACT:
        return models.SearchParams(exact=True)
    return models.SearchParams(hnsw_ef=int(setting.removeprefix("hnsw_ef=")))


def hnsw_setting(ef: int) -> str:
    return f"hnsw_ef={ef}"


def setting_value(setting: str) -> str | int:
    return setting if setting == EXACT else int(setting.removeprefix("hnsw_ef="))


SEARCH_SETTINGS = [EXACT, *map(hnsw_setting, HNSW_EFS)]


def collection_state(info: models.CollectionInfo) -> dict:
    return {
        "status": info.status.value,
        "optimizer_status": str(info.optimizer_status),
        "points_count": info.points_count,
        "indexed_vectors_count": info.indexed_vectors_count,
        "segments_count": info.segments_count,
    }


def storage_sizes(name: str) -> pd.Series:
    """Folder sizes in bytes inside the test container, down to the subfolders of the segments."""
    result = subprocess.run(
        ["docker", "exec", CONTAINER, "du", "-b", "-d", str(STORAGE_DEPTH), f"{STORAGE_DIR}/{name}"],
        capture_output=True,
        text=True,
        check=True,
    )
    sizes = {}
    for line in result.stdout.splitlines():
        size, path = line.split("\t", 1)
        sizes[path.removeprefix(f"{STORAGE_DIR}/")] = int(size)
    return pd.Series(sizes, dtype="int64").sort_index()


def create_index_collection(client: QdrantClient, name: str, m: int, ef_construct: int) -> None:
    """Recreate the collection with indexing switched off, so loading builds no index."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config=models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=m, ef_construct=ef_construct, full_scan_threshold=FULL_SCAN_THRESHOLD),
        optimizers_config=models.OptimizersConfigDiff(default_segment_number=1, indexing_threshold=0),
    )
    for field in PAYLOAD_INDEXES:
        client.create_payload_index(name, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD)


def wait_for_index(client: QdrantClient, name: str, start: float) -> float:
    """Seconds from start to the first of STABLE_POLLS polls in a row with a complete index."""
    streak, streak_start = 0, start
    while True:
        polled = time.perf_counter()
        info = client.get_collection(name)
        ready = (
            info.status == models.CollectionStatus.GREEN
            and info.optimizer_status == models.OptimizersStatusOneOf.OK
            and (info.indexed_vectors_count or 0) >= EXPECTED_STORED
        )
        if ready:
            if streak == 0:
                streak_start = polled
            streak += 1
            if streak == STABLE_POLLS:
                return streak_start - start
        else:
            streak = 0
        require(
            polled - start < INDEX_TIMEOUT_SECONDS, f"{name}: index not ready after {INDEX_TIMEOUT_SECONDS} s: {info}"
        )
        time.sleep(POLL_SECONDS)


def build_index(
    client: QdrantClient, model: str, m: int, ef_construct: int, name: str, train: pd.DataFrame, vectors: np.ndarray
) -> dict:
    """Load all stored images without an index, then build the HNSW index and time it."""
    create_index_collection(client, name, m, ef_construct)
    upload_seconds = upload(client, name, train, vectors)
    check_counts(client, name, train)
    total = client.count(name, exact=True).count
    require(total == EXPECTED_STORED, f"{name}: {total} points, expected {EXPECTED_STORED}")
    loaded = client.get_collection(name)
    sizes_loaded = storage_sizes(name)

    client.update_collection(name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1))
    indexing_seconds = wait_for_index(client, name, time.perf_counter())
    return {
        "model": model,
        "upload_seconds": upload_seconds,
        "indexing_seconds": indexing_seconds,
        "loaded": loaded,
        "indexed": client.get_collection(name),
        "sizes_loaded": sizes_loaded,
        "sizes_indexed": storage_sizes(name),
    }


def top_ids(client: QdrantClient, name: str, params: models.SearchParams, vector: np.ndarray) -> list[str]:
    hits = client.query_points(name, query=vector.tolist(), limit=TOP_K, search_params=params, with_payload=False)
    return [str(hit.id) for hit in hits.points]


def grouped_search(
    client: QdrantClient,
    name: str,
    params: models.SearchParams,
    vector: np.ndarray,
    query_filter: models.Filter | None = None,
    fields: list[str] | None = None,
) -> models.GroupsResult:
    return client.query_points_groups(
        name,
        query=vector.tolist(),
        group_by=GROUP_BY,
        group_size=1,
        limit=TOP_K,
        query_filter=query_filter,
        search_params=params,
        with_payload=fields or False,
    )


def grouped_results(
    client: QdrantClient, name: str, params: models.SearchParams, query_filter: models.Filter | None, vector: np.ndarray
) -> dict[str, list]:
    """The best image of each of the TOP_K most similar lesions, as lists in rank order."""
    groups = grouped_search(client, name, params, vector, query_filter, RESULT_FIELDS).groups
    require(len(groups) == TOP_K, f"{name}: a grouped search returned {len(groups)} lesions")
    hits = [group.hits[0] for group in groups]
    return {
        "point_ids": [str(hit.id) for hit in hits],
        "lesion_ids": [str(group.id) for group in groups],
        "diagnoses": [hit.payload["diagnosis"] for hit in hits],
        "labels": [hit.payload.get("benign_malignant") for hit in hits],
    }


def timed(
    search: Callable[[np.ndarray], object], vectors: np.ndarray, warmup: int = WARMUP_QUERIES
) -> tuple[list, np.ndarray]:
    """Run one query at a time after a warm-up; return the results and the seconds per query."""
    for vector in vectors[:warmup]:
        search(vector)
    results, seconds = [], []
    for vector in vectors:
        start = time.perf_counter()
        results.append(search(vector))
        seconds.append(time.perf_counter() - start)
    return results, np.array(seconds)


def numeric_counters(node: object, path: str = "") -> dict[str, float]:
    """Every numeric leaf of the telemetry JSON, keyed by its path."""
    if isinstance(node, dict):
        children = node.items()
    elif isinstance(node, list):
        children = enumerate(node)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        return {path: node}
    else:
        return {}
    counters = {}
    for key, child in children:
        counters |= numeric_counters(child, f"{path}/{key}")
    return counters


def telemetry() -> dict[str, float]:
    with urllib.request.urlopen(TELEMETRY_URL, timeout=30) as response:
        return numeric_counters(json.load(response)["result"])


def changed_counters(before: dict[str, float], after: dict[str, float]) -> pd.DataFrame:
    """Counters with hnsw, plain or exact in their path whose value changed; new counters start from nothing."""
    changed = {
        path: {"before": before.get(path), "after": value, "change": value - before.get(path, 0)}
        for path, value in after.items()
        if before.get(path) != value and any(term in path.lower() for term in TELEMETRY_TERMS)
    }
    return pd.DataFrame(changed).T


def print_section(title: str, frame: pd.DataFrame | pd.Series) -> None:
    print(f"\n{title}")
    print(frame.to_string())


def print_changed_counters(title: str, before: dict[str, float], after: dict[str, float]) -> None:
    changed = changed_counters(before, after)
    if changed.empty:
        print(f"\n{title}: none with {', '.join(TELEMETRY_TERMS)} in their path")
    else:
        print_section(title, changed)


def print_demo_collections() -> None:
    client = demo_client()
    rows = {}
    for model in sorted(MODELS):
        info = client.get_collection(f"{COLLECTION_PREFIX}{model}")
        rows[f"{COLLECTION_PREFIX}{model}"] = {
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "segments_count": info.segments_count,
            "indexing_threshold": info.config.optimizer_config.indexing_threshold,
            "full_scan_threshold": info.config.hnsw_config.full_scan_threshold,
        }
    print_section("Demo server collections (read only)", pd.DataFrame(rows).T)


def print_build(build: dict) -> None:
    states = pd.DataFrame(
        {"after loading": collection_state(build["loaded"]), "after indexing": collection_state(build["indexed"])}
    )
    print_section("Collection state", states)
    print(f"\nUpload seconds: {build['upload_seconds']:.1f}")
    print(f"Indexing seconds: {build['indexing_seconds']:.2f}")
    config = build["indexed"].config
    print_section("HNSW settings reported by the test server", pd.Series(config.hnsw_config.model_dump()))
    print_section("Optimizer settings reported by the test server", pd.Series(config.optimizer_config.model_dump()))
    sizes = pd.DataFrame({"after loading": build["sizes_loaded"], "after indexing": build["sizes_indexed"]})
    print_section("Folder sizes in bytes", sizes.astype("Int64"))


def print_search_checks(client: QdrantClient, name: str, vectors: np.ndarray) -> None:
    results, latencies = {}, {}
    for setting in [EXACT, *map(hnsw_setting, CHECK_HNSW_EFS)]:
        results[setting], latencies[setting] = timed(partial(top_ids, client, name, search_params(setting)), vectors)

    rows = {}
    for setting, ids in results.items():
        overlap = [len(set(found) & set(exact)) / TOP_K for found, exact in zip(ids, results[EXACT])]
        differing = sum(set(found) != set(exact) for found, exact in zip(ids, results[EXACT]))
        rows[setting] = {
            f"recall@{TOP_K}": np.mean(overlap),
            "queries differing from exact": differing,
            "median latency ms": 1000 * np.median(latencies[setting]),
        }
    print_section(f"Top {TOP_K} without filter, {len(vectors)} validation queries", pd.DataFrame(rows).T.round(4))

    grouped = {}
    for setting in [EXACT, hnsw_setting(GROUP_HNSW_EF)]:
        _, seconds = timed(partial(grouped_search, client, name, search_params(setting)), vectors)
        grouped[setting] = 1000 * np.median(seconds)
    print_section(
        f"Grouped search by {GROUP_BY} ({TOP_K} groups, group size 1), median latency ms", pd.Series(grouped).round(3)
    )


def print_telemetry_changes(client: QdrantClient, name: str, vectors: np.ndarray) -> None:
    params = search_params(hnsw_setting(TELEMETRY_HNSW_EF))
    before = telemetry()
    for vector in vectors:
        top_ids(client, name, params, vector)
    print_changed_counters(
        f"Telemetry counters changed by {len(vectors)} searches with {hnsw_setting(TELEMETRY_HNSW_EF)}",
        before,
        telemetry(),
    )


def run_check(args: argparse.Namespace) -> None:
    train, queries = load_data()
    print_demo_collections()

    client = test_client()
    model, name = CHECK["model"], CHECK["name"]
    build = build_index(client, model, CHECK["m"], CHECK["ef_construct"], name, train, training_vectors(model, train))
    print_build(build)

    sample = queries.sample(n=QUERY_SAMPLE, random_state=SAMPLE_SEED)
    vectors = training_vectors(model, sample)
    print_search_checks(client, name, vectors)
    print_telemetry_changes(client, name, vectors)


class Progress:
    """One line per finished unit with the elapsed time and an estimate of the time left."""

    def __init__(self, total: int, done: int) -> None:
        self.total, self.done, self.finished_now = total, done, 0
        self.start = time.perf_counter()

    def step(self, name: str) -> None:
        self.done += 1
        self.finished_now += 1
        elapsed = time.perf_counter() - self.start
        left = elapsed / self.finished_now * (self.total - self.done)
        print(f"{self.done}/{self.total} {name}: {elapsed:.0f} s elapsed, about {left:.0f} s left", flush=True)


def write_table(frame: pd.DataFrame, path: Path) -> None:
    """Write through a temporary file, so a partly written file never has the final name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    if path.suffix == ".parquet":
        frame.to_parquet(part, index=False)
    else:
        frame.to_csv(part, index=False)
    part.replace(path)


def bench_collections() -> list[dict]:
    collections = []
    for model in sorted(MODELS):
        for m in M_VALUES:
            for ef_construct in EF_CONSTRUCTS:
                for repeat in REPEATS if (m, ef_construct) == REPEATED else REPEATS[:1]:
                    suffix = "" if repeat == 1 else f"_r{repeat}"
                    collection = f"bench_{model}_m{m}_efc{ef_construct}{suffix}"
                    spec = {"model": model, "m": m, "ef_construct": ef_construct, "repeat": repeat}
                    collections.append(spec | {"collection": collection})
    return collections


def exact_collection(model: str) -> str:
    m, ef_construct = REPEATED
    return f"bench_{model}_m{m}_efc{ef_construct}"


class ModelVectors:
    """Embeddings of an image table per model, loaded when first needed."""

    def __init__(self, queries: pd.DataFrame) -> None:
        self.queries = queries
        self.loaded: dict[str, np.ndarray] = {}

    def __getitem__(self, model: str) -> np.ndarray:
        if model not in self.loaded:
            self.loaded[model] = training_vectors(model, self.queries)
        return self.loaded[model]


def index_folder_bytes(sizes: pd.Series) -> tuple[int, int]:
    """Bytes of the largest vector_index folder and of vector_storage in the same segment."""
    indexes = sizes[sizes.index.str.endswith("/vector_index")]
    require(not indexes.empty, "no vector_index folder in the collection")
    segment = indexes.idxmax().rsplit("/", 1)[0]
    return int(indexes.max()), int(sizes[f"{segment}/vector_storage"])


def run_build(args: argparse.Namespace) -> None:
    train, _ = load_data()
    client = test_client()
    collections = bench_collections()
    rows = pd.read_csv(BUILD_PATH).to_dict("records") if BUILD_PATH.exists() else []
    finished = {row["collection"] for row in rows}
    versions = {"qdrant_version": client.info().version, "qdrant_client_version": metadata.version("qdrant-client")}
    vectors = ModelVectors(train)
    progress = Progress(len(collections), len(finished & {spec["collection"] for spec in collections}))

    for position in np.random.default_rng(BUILD_SEED).permutation(len(collections)):
        spec = collections[position]
        if spec["collection"] in finished:
            continue
        build = build_index(
            client, spec["model"], spec["m"], spec["ef_construct"], spec["collection"], train, vectors[spec["model"]]
        )
        index_bytes, storage_bytes = index_folder_bytes(build["sizes_indexed"])
        indexed = build["indexed"]
        rows.append(
            {
                **spec,
                "points": indexed.points_count,
                "indexed_vectors": indexed.indexed_vectors_count,
                "segments": indexed.segments_count,
                "upload_seconds": build["upload_seconds"],
                "indexing_seconds": build["indexing_seconds"],
                "vector_index_bytes": index_bytes,
                "vector_storage_bytes": storage_bytes,
                **versions,
            }
        )
        write_table(pd.DataFrame(rows), BUILD_PATH)
        progress.step(spec["collection"])
    print(f"Wrote {BUILD_PATH.relative_to(REPO_ROOT).as_posix()}")


def labelled(queries: pd.DataFrame) -> np.ndarray:
    return queries["benign_malignant"].notna().to_numpy()


def run_searches(
    pool: ThreadPoolExecutor,
    client: QdrantClient,
    name: str,
    setting: str,
    queries: pd.DataFrame,
    vectors: np.ndarray,
    query_filters: dict[str, models.Filter | None],
    plain: bool,
) -> pd.DataFrame:
    """Raw results of one setting: plain top ids and grouped results per search, in query order."""
    params = search_params(setting)
    parts = []
    if plain:
        ids = list(pool.map(partial(top_ids, client, name, params), vectors))
        query_ids = queries["image_id"].to_numpy()
        parts.append(pd.DataFrame({"query_image_id": query_ids, "point_ids": ids, "search": PLAIN}))
    for search, query_filter in query_filters.items():
        rows = labelled(queries) if search == LABEL else np.ones(len(queries), dtype=bool)
        results = list(pool.map(partial(grouped_results, client, name, params, query_filter), vectors[rows]))
        query_ids = queries.loc[rows, "image_id"].to_numpy()
        parts.append(pd.DataFrame(results).assign(query_image_id=query_ids, search=search))
    return pd.concat(parts, ignore_index=True).assign(setting=setting).reindex(columns=RAW_COLUMNS)


def results_of(raw: pd.DataFrame, setting: str, queries: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Raw results of one setting per search, indexed like the queries they belong to."""
    part = raw[raw["setting"] == setting]
    results = {}
    for search in part["search"].unique():
        subset = queries[labelled(queries)] if search == LABEL else queries
        frame = part[part["search"] == search]
        require(
            frame["query_image_id"].tolist() == subset["image_id"].tolist(),
            f"{setting} {search}: the saved query order differs from the queries",
        )
        results[search] = frame.set_index(subset.index)
    return results


def overlap_at(found: pd.Series, reference: pd.Series, k: int) -> np.ndarray:
    return np.array([len(set(f[:k]) & set(r[:k])) / k for f, r in zip(found, reference)])


def scope_rows(
    results: dict[str, pd.DataFrame], exact: dict[str, pd.DataFrame], queries: pd.DataFrame, stored: pd.DataFrame
) -> pd.DataFrame:
    """Recall against exact and precision per query source scope and k, with the number of queries used."""
    rows = {}
    for search, frame in results.items():
        sources = queries.loc[frame.index, "source"]
        column = "point_ids" if search == PLAIN else "lesion_ids"
        recall = RECALL_COLUMNS[search]
        for k in PRECISION_KS:
            overlap = pd.Series(overlap_at(frame[column], exact[search][column], k), index=frame.index)
            for scope, part in [(ALL_SOURCES, overlap), *overlap.groupby(sources)]:
                rows.setdefault((scope, k), {"query_source": scope, "k": k})
                rows[scope, k] |= {recall: part.mean(), f"{recall}_queries": len(part)}
        if search in PRECISION_TARGETS:
            class_column, returned_column = PRECISION_TARGETS[search]
            subset = queries.loc[frame.index]
            shares = class_shares(stored, class_column)
            for row in precision_rows(search, subset, subset[class_column], frame[returned_column], shares):
                rows.setdefault((row["query_source"], row["k"]), {"query_source": row["query_source"], "k": row["k"]})
                rows[row["query_source"], row["k"]] |= {
                    f"{search}_precision": row["precision"],
                    f"{search}_precision_queries": row["queries"],
                }
    return pd.DataFrame(list(rows.values()))


def quality_path(collection: str) -> Path:
    return RAW_DIR / "quality" / f"{collection}.parquet"


def quality_summary(collections: list[dict], queries: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for spec in collections:
        exact_path = quality_path(exact_collection(spec["model"]))
        if not (quality_path(spec["collection"]).exists() and exact_path.exists()):
            continue
        raw = pd.read_parquet(quality_path(spec["collection"]))
        exact = results_of(pd.read_parquet(exact_path), EXACT, queries)
        for setting in raw["setting"].unique():
            table = scope_rows(results_of(raw, setting, queries), exact, queries, train)
            table = table[table["query_source"] == ALL_SOURCES].drop(columns="query_source")
            tables.append(table.assign(**spec, hnsw_ef=setting_value(setting)))
    summary = pd.concat(tables, ignore_index=True)
    keys = ["model", "m", "ef_construct", "repeat", "collection", "hnsw_ef", "k"]
    return summary[[*keys, *summary.columns.drop(keys)]]


def run_quality(args: argparse.Namespace) -> None:
    train, queries = load_data()
    client = test_client()
    # The exact searches run first, because every recall is measured against them.
    collections = sorted(bench_collections(), key=lambda spec: spec["collection"] != exact_collection(spec["model"]))
    vectors = ModelVectors(queries)
    query_filters = {DIAGNOSIS: None, LABEL: LABEL_FILTER}
    progress = Progress(len(collections), sum(quality_path(spec["collection"]).exists() for spec in collections))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for spec in collections:
            path = quality_path(spec["collection"])
            if path.exists():
                continue
            settings = SEARCH_SETTINGS if spec["collection"] == exact_collection(spec["model"]) else SEARCH_SETTINGS[1:]
            search = partial(run_searches, pool, client, spec["collection"])
            model_vectors = vectors[spec["model"]]
            raw = pd.concat(
                [search(setting, queries, model_vectors, query_filters, True) for setting in settings],
                ignore_index=True,
            )
            write_table(raw, path)
            write_table(quality_summary(collections, queries, train), QUALITY_PATH)
            progress.step(spec["collection"])
    write_table(quality_summary(collections, queries, train), QUALITY_PATH)
    print(f"Wrote {QUALITY_PATH.relative_to(REPO_ROOT).as_posix()}")


def filters_path(model: str, setup_name: str) -> Path:
    return RAW_DIR / "filters" / f"{model}_{setup_name}.parquet"


def filters_summary(setups: list[dict], queries: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for model in sorted(MODELS):
        for setup in setups:
            path = filters_path(model, setup["name"])
            if not path.exists():
                continue
            raw = pd.read_parquet(path)
            setup_queries = select_queries(queries, setup, "val")
            stored = train[train["source"].isin(setup["train_sources"])]
            exact = results_of(raw, EXACT, setup_queries)
            for setting in raw["setting"].unique():
                table = scope_rows(results_of(raw, setting, setup_queries), exact, setup_queries, stored)
                tables.append(table.assign(model=model, setup=setup["name"], hnsw_ef=setting_value(setting)))
    summary = pd.concat(tables, ignore_index=True)
    keys = ["model", "setup", "query_source", "hnsw_ef", "k"]
    return summary[[*keys, *summary.columns.drop(keys)]]


def compare_with_a3(summary: pd.DataFrame) -> None:
    reference = pd.read_csv(A3_PRECISION_PATH)
    exact = summary[summary["hnsw_ef"] == EXACT]
    keys = ["model", "setup", "query_source", "k"]
    differences = []
    for target in PRECISION_TARGETS:
        merged = exact.merge(reference[reference["target"] == target], on=keys)
        differences.append((merged[f"{target}_precision"] - merged["precision"]).abs())
    difference = pd.concat(differences)
    print(f"\nExact precision against {A3_PRECISION_PATH.name}: {len(difference)} of {len(reference)} rows compared")
    print(f"Rows differing by more than 1e-9: {int((difference > 1e-9).sum())}")
    print(f"Largest difference: {difference.max():.3e}")


def run_filters(args: argparse.Namespace) -> None:
    train, queries = load_data()
    client = test_client()
    setups = json.loads(SETUPS_PATH.read_text(encoding="utf-8"))
    units = [(model, setup) for model in sorted(MODELS) for setup in setups]
    progress = Progress(len(units), sum(filters_path(model, setup["name"]).exists() for model, setup in units))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for model, setup in units:
            path = filters_path(model, setup["name"])
            if path.exists():
                print(f"{model} {setup['name']}: finished earlier, telemetry not measured")
                continue
            name = exact_collection(model)
            setup_queries = select_queries(queries, setup, "val")
            vectors = training_vectors(model, setup_queries)
            query_filters = {
                DIAGNOSIS: stored_filter(setup["train_sources"], False),
                LABEL: stored_filter(setup["train_sources"], True),
            }
            before = telemetry()
            raw = pd.concat(
                [
                    run_searches(pool, client, name, setting, setup_queries, vectors, query_filters, False)
                    for setting in SEARCH_SETTINGS
                ],
                ignore_index=True,
            )
            print_changed_counters(f"{model} {setup['name']}: telemetry counters changed", before, telemetry())
            write_table(raw, path)
            write_table(filters_summary(setups, queries, train), FILTERS_PATH)
            progress.step(f"{model} {setup['name']}")

    summary = filters_summary(setups, queries, train)
    write_table(summary, FILTERS_PATH)
    print(f"Wrote {FILTERS_PATH.relative_to(REPO_ROOT).as_posix()}")
    compare_with_a3(summary)


def latency_path(round_number: int, collection: str) -> Path:
    return RAW_DIR / "latency" / f"round{round_number}_{collection}.parquet"


def latency_plan(collections: list[dict]) -> list[tuple[int, dict, list[str]]]:
    """Per round a new fixed random order of the collections and of the search settings of each."""
    plan = []
    for round_number in LATENCY_ROUNDS:
        rng = np.random.default_rng(round_number)
        for position in rng.permutation(len(collections)):
            settings = [SEARCH_SETTINGS[i] for i in rng.permutation(len(SEARCH_SETTINGS))]
            plan.append((round_number, collections[position], settings))
    return plan


def latency_summary(plan: list[tuple[int, dict, list[str]]]) -> pd.DataFrame:
    parts = [
        pd.read_parquet(latency_path(round_number, spec["collection"])).assign(round=round_number, **spec)
        for round_number, spec, _ in plan
        if latency_path(round_number, spec["collection"]).exists()
    ]
    times = pd.concat(parts, ignore_index=True)
    times["ms"] = 1000 * times["seconds"]
    # Grouped by the setting text, because hnsw_ef mixes "exact" and numbers.
    keys = ["model", "m", "ef_construct", "setting"]
    summary = times.groupby(keys)["ms"].agg(median_ms="median", p95_ms=lambda ms: ms.quantile(0.95))
    rounds = times.pivot_table(index=keys, columns="round", values="ms", aggfunc="median")
    rounds.columns = [f"median_ms_round_{round_number}" for round_number in rounds.columns]
    summary = summary.join(rounds).reset_index()
    summary.insert(3, "hnsw_ef", summary.pop("setting").map(setting_value))
    return summary


def run_latency(args: argparse.Namespace) -> None:
    _, queries = load_data()
    client = test_client()
    sample = queries.sample(n=LATENCY_QUERIES, random_state=SAMPLE_SEED)
    vectors = ModelVectors(sample)
    plan = latency_plan([spec for spec in bench_collections() if spec["repeat"] == 1])
    progress = Progress(len(plan), sum(latency_path(r, spec["collection"]).exists() for r, spec, _ in plan))

    for round_number, spec, settings in plan:
        path = latency_path(round_number, spec["collection"])
        if path.exists():
            continue
        parts = []
        for setting in settings:
            search = partial(top_ids, client, spec["collection"], search_params(setting))
            _, seconds = timed(search, vectors[spec["model"]], warmup=LATENCY_WARMUP)
            parts.append(pd.DataFrame({"setting": setting, "query_image_id": sample["image_id"], "seconds": seconds}))
        write_table(pd.concat(parts, ignore_index=True), path)
        write_table(latency_summary(plan), LATENCY_PATH)
        progress.step(f"round {round_number} {spec['collection']}")
    write_table(latency_summary(plan), LATENCY_PATH)
    print(f"Wrote {LATENCY_PATH.relative_to(REPO_ROOT).as_posix()}")


COMMANDS = {
    "check": run_check,
    "build": run_build,
    "quality": run_quality,
    "filters": run_filters,
    "latency": run_latency,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--workers", type=int, default=WORKERS, help="search threads for quality and filters")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
