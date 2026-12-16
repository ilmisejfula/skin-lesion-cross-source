"""Load the embeddings of the training images into Qdrant, one collection per model."""

import argparse
import time
import uuid

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import examples, require
from embed import EMBEDDING_DIM, MODELS, SOURCES, VECTORS_DIR

QDRANT_URL = "http://localhost:6333"
COLLECTION_PREFIX = "skin_lesions_"
BATCH_SIZE = 256
WAIT_TIMEOUT_SECONDS = 600
SELF_SEARCHES = 5
SAMPLE_SEED = 0
# Fixed namespace, so the same image always gets the same point ID.
POINT_NAMESPACE = uuid.NAMESPACE_URL

PAYLOAD_FIELDS = [
    "image_id",
    "source",
    "sub_source",
    "image_type",
    "lesion_id",
    "diagnosis",
    "benign_malignant",
    "age",
    "sex",
    "site",
    "skin_type",
    "confirmation",
]
PAYLOAD_INDEXES = {
    "source": models.PayloadSchemaType.KEYWORD,
    "diagnosis": models.PayloadSchemaType.KEYWORD,
    "benign_malignant": models.PayloadSchemaType.KEYWORD,
    "sex": models.PayloadSchemaType.KEYWORD,
    "site": models.PayloadSchemaType.KEYWORD,
    "age": models.PayloadSchemaType.FLOAT,
}


def point_id(source: str, image_id: str) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{source}/{image_id}"))


def load_training() -> pd.DataFrame:
    table = pd.read_parquet(METADATA_PATH)
    train = table[table["exclude_reason"].isna() & (table["split"] == "train")]
    return train.sort_values(["source", "image_id"], ignore_index=True)


def training_vectors(model: str, train: pd.DataFrame) -> np.ndarray:
    """Return the embedding of every training image in the row order of train; other images are ignored."""
    embeddings = np.empty((len(train), EMBEDDING_DIM), dtype=np.float32)
    for source in SOURCES:
        rows = (train["source"] == source).to_numpy()
        image_ids = train.loc[rows, "image_id"]
        with np.load(VECTORS_DIR / model / f"{source}.npz") as vectors:
            position = pd.Series(np.arange(len(vectors["image_ids"])), index=vectors["image_ids"])
            missing = image_ids[~image_ids.isin(position.index)]
            require(missing.empty, f"{model}/{source}: {len(missing)} training images have no embedding: {examples(missing)}")
            embeddings[rows] = vectors["embeddings"][position[image_ids].to_numpy()]
    return embeddings


def payloads(train: pd.DataFrame) -> list[dict[str, object]]:
    records = train[PAYLOAD_FIELDS].astype(object).to_dict("records")
    return [{key: value for key, value in record.items() if not pd.isna(value)} for record in records]


def recreate_collection(client: QdrantClient, name: str) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name, vectors_config=models.VectorParams(size=EMBEDDING_DIM, distance=models.Distance.COSINE)
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(name, field_name=field, field_schema=schema)


def wait_until_green(client: QdrantClient, name: str) -> None:
    deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
    while client.get_collection(name).status != models.CollectionStatus.GREEN:
        require(time.monotonic() < deadline, f"{name} is not green after {WAIT_TIMEOUT_SECONDS} s")
        time.sleep(1)


def upload(client: QdrantClient, name: str, train: pd.DataFrame, vectors: np.ndarray) -> float:
    """Upload all points in batches, wait for a green status and return the seconds taken."""
    ids = [point_id(source, image_id) for source, image_id in zip(train["source"], train["image_id"])]
    point_payloads = payloads(train)
    start = time.perf_counter()
    for first in range(0, len(ids), BATCH_SIZE):
        batch = range(first, min(first + BATCH_SIZE, len(ids)))
        points = [models.PointStruct(id=ids[i], vector=vectors[i].tolist(), payload=point_payloads[i]) for i in batch]
        client.upsert(name, points=points, wait=True)
        print(f"{name}: {batch.stop} / {len(ids)} points", end="\r", flush=True)
    print()
    wait_until_green(client, name)
    return time.perf_counter() - start


def check_counts(client: QdrantClient, name: str, train: pd.DataFrame) -> None:
    expected = train["source"].value_counts().reindex(SOURCES, fill_value=0)
    stored = pd.Series(
        {
            source: client.count(
                name,
                count_filter=models.Filter(
                    must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
                ),
                exact=True,
            ).count
            for source in SOURCES
        }
    )
    total = client.count(name, exact=True).count
    counts = pd.DataFrame({"metadata": expected, "qdrant": stored})
    counts.loc["total"] = [len(train), total]
    print(counts.to_string())
    require((counts["metadata"] == counts["qdrant"]).all(), f"{name}: point counts differ from the metadata")


def check_self_search(client: QdrantClient, name: str, train: pd.DataFrame, vectors: np.ndarray) -> None:
    """An exact search with an image's own vector must return the image itself first."""
    print("Self search:")
    for position in train.sample(n=SELF_SEARCHES, random_state=SAMPLE_SEED).index:
        row = train.loc[position]
        expected_id = point_id(row["source"], row["image_id"])
        hits = client.query_points(
            name,
            query=vectors[position].tolist(),
            limit=1,
            search_params=models.SearchParams(exact=True),
        ).points
        require(hits and str(hits[0].id) == expected_id, f"{name}: self search for {row['image_id']} failed")
        print(f"  {row['image_id']}: first hit is itself, score {hits[0].score:.6f}")


def load_collection(client: QdrantClient, model: str, train: pd.DataFrame) -> None:
    name = f"{COLLECTION_PREFIX}{model}"
    vectors = training_vectors(model, train)
    recreate_collection(client, name)
    seconds = upload(client, name, train, vectors)

    info = client.get_collection(name)
    print(f"\n{name}")
    check_counts(client, name, train)
    print(f"Status: {info.status.value}")
    print(f"Indexed vectors: {info.indexed_vectors_count}")
    print(f"Upload seconds: {seconds:.1f}")
    example = client.retrieve(name, ids=[point_id(train.at[0, "source"], train.at[0, "image_id"])])[0]
    print(f"Example payload: {example.payload}")
    check_self_search(client, name, train, vectors)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="all", choices=[*sorted(MODELS), "all"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = load_training()
    client = QdrantClient(url=QDRANT_URL)
    for model in sorted(MODELS) if args.model == "all" else [args.model]:
        load_collection(client, model, train)


if __name__ == "__main__":
    main()
