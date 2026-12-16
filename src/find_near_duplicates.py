"""List candidate near-duplicate image pairs from the saved embeddings; nothing is removed."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import REPO_ROOT, examples, require
from embed import DEVICE, MODELS, SOURCES, VECTORS_DIR
from standardize_images import output_path

COUNTS_PATH = REPO_ROOT / "results" / "A3_similarity_counts.csv"
SAME_GROUP_PATH = REPO_ROOT / "results" / "A3_same_group_similarity.csv"
CANDIDATES_PATH = VECTORS_DIR / "near_duplicate_candidates.csv"
SHEETS_DIR = REPO_ROOT / "cache" / "near_duplicates"

THRESHOLDS = [0.90, 0.95, 0.97, 0.98, 0.99]
TOP_PAIRS = 5000
CHUNK_ROWS = 1024
REPORTED_RANKS = [1, 100, 300, 1000, 3000, 5000]
PAIR_COLUMNS = ["source", "image_id", "group_id", "split", "diagnosis"]

SHEET_START_RANKS = [1, 101, 301, 1001, 3001]
PAIRS_PER_SHEET = 20
SHEET_COLUMNS = 4
TILE = 200
IMAGE_GAP = 6
PAIR_GAP = 32
LINE_HEIGHT = 16
TEXT_LINES = 4
FONT_SIZE = 13


@dataclass
class PairScan:
    counts: np.ndarray  # pairs at or above each threshold, shape (thresholds, source pairs)
    same_group_similarity: np.ndarray
    same_group_source: np.ndarray
    top_similarity: np.ndarray
    top_first: np.ndarray
    top_second: np.ndarray


def load_used() -> pd.DataFrame:
    table = pd.read_parquet(METADATA_PATH, columns=[*PAIR_COLUMNS, "exclude_reason"])
    return table[table["exclude_reason"].isna()].drop(columns="exclude_reason")


def load_vectors(model: str, used: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the metadata rows in embedding order and the embeddings, raising if the image sets differ."""
    index_parts, embedding_parts = [], []
    for source in SOURCES:
        with np.load(VECTORS_DIR / model / f"{source}.npz") as vectors:
            index_parts.append(pd.DataFrame({"source": source, "image_id": vectors["image_ids"]}))
            embedding_parts.append(vectors["embeddings"])
    index = pd.concat(index_parts, ignore_index=True)

    embedded = set(zip(index["source"], index["image_id"]))
    expected = set(zip(used["source"], used["image_id"]))
    require(
        embedded == expected,
        f"{model}: embeddings and used images differ; "
        f"missing {examples(image_id for _, image_id in expected - embedded)}; "
        f"extra {examples(image_id for _, image_id in embedded - expected)}",
    )
    rows = index.merge(used, on=["source", "image_id"], how="left", validate="one_to_one")
    return rows, np.concatenate(embedding_parts)


def scan_pairs(embeddings: np.ndarray, source_codes: np.ndarray, group_codes: np.ndarray) -> PairScan:
    """Compare every pair once on the GPU, one block of rows against all later columns at a time."""
    vectors = torch.nn.functional.normalize(torch.from_numpy(embeddings).to(DEVICE), dim=1)
    sources = torch.from_numpy(source_codes).to(DEVICE)
    groups = torch.from_numpy(group_codes).to(DEVICE)
    n = len(vectors)
    positions = torch.arange(n, device=DEVICE)
    n_combinations = len(SOURCES) ** 2

    counts = torch.zeros(len(THRESHOLDS), n_combinations, dtype=torch.int64, device=DEVICE)
    same_similarity, same_source = [], []
    top_similarity = torch.empty(0, device=DEVICE)
    top_flat = torch.empty(0, dtype=torch.int64, device=DEVICE)

    for start in range(0, n, CHUNK_ROWS):
        rows = positions[start : start + CHUNK_ROWS]
        similarity = vectors[rows] @ vectors.T
        later = positions[None, :] > rows[:, None]
        same = (groups[rows, None] == groups[None, :]) & (groups[rows, None] >= 0)
        different = later & ~same

        same_pairs = later & same
        same_similarity.append(similarity[same_pairs].cpu())
        same_source.append(sources[rows, None].expand_as(similarity)[same_pairs].cpu())

        # Unordered source combination, so (a, b) and (b, a) are counted together.
        combination = (
            torch.minimum(sources[rows, None], sources[None, :]) * len(SOURCES)
            + torch.maximum(sources[rows, None], sources[None, :])
        )
        for k, threshold in enumerate(THRESHOLDS):
            hits = different & (similarity >= threshold)
            counts[k] += torch.bincount(combination[hits], minlength=n_combinations)

        candidates = similarity.masked_fill(~different, -2).flatten()
        chunk_top = candidates.topk(min(TOP_PAIRS, candidates.numel()))
        top_similarity = torch.cat([top_similarity, chunk_top.values])
        top_flat = torch.cat([top_flat, chunk_top.indices + start * n])
        best = top_similarity.topk(min(TOP_PAIRS, len(top_similarity)))
        top_similarity, top_flat = best.values, top_flat[best.indices]

    valid = top_similarity > -2
    top_similarity, top_flat = top_similarity[valid].cpu().numpy(), top_flat[valid].cpu().numpy()
    return PairScan(
        counts=counts.cpu().numpy(),
        same_group_similarity=torch.cat(same_similarity).numpy(),
        same_group_source=torch.cat(same_source).numpy(),
        top_similarity=top_similarity,
        top_first=top_flat // n,
        top_second=top_flat % n,
    )


def count_table(model: str, scan: PairScan) -> pd.DataFrame:
    rows = []
    for a, source_a in enumerate(SOURCES):
        for b in range(a, len(SOURCES)):
            for k, threshold in enumerate(THRESHOLDS):
                pairs = int(scan.counts[k, a * len(SOURCES) + b])
                rows.append(
                    {"model": model, "source_a": source_a, "source_b": SOURCES[b], "threshold": threshold, "pairs": pairs}
                )
    return pd.DataFrame(rows)


def same_group_table(model: str, scan: PairScan) -> pd.DataFrame:
    rows = []
    for code, source in enumerate(SOURCES):
        similarity = scan.same_group_similarity[scan.same_group_source == code]
        p5, p50, p95 = np.percentile(similarity, [5, 50, 95]) if len(similarity) else (np.nan,) * 3
        rows.append({"model": model, "source": source, "pairs": len(similarity), "p5": p5, "p50": p50, "p95": p95})
    return pd.DataFrame(rows)


def candidate_table(model: str, scan: PairScan, rows: pd.DataFrame) -> pd.DataFrame:
    first = rows.iloc[scan.top_first][PAIR_COLUMNS].reset_index(drop=True).add_suffix("_a")
    second = rows.iloc[scan.top_second][PAIR_COLUMNS].reset_index(drop=True).add_suffix("_b")
    ranks = pd.DataFrame(
        {"model": model, "rank": np.arange(1, len(scan.top_similarity) + 1), "similarity": scan.top_similarity}
    )
    return pd.concat([ranks, first, second], axis=1)


def find_candidates(model: str, used: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, embeddings = load_vectors(model, used)
    source_codes = rows["source"].map(SOURCES.index).to_numpy(dtype=np.int64)
    # A missing group_id gets code -1 and never forms a same-group pair.
    group_codes, _ = pd.factorize(rows["source"] + "/" + rows["group_id"])
    scan = scan_pairs(embeddings, source_codes, group_codes.astype(np.int64))
    return count_table(model, scan), same_group_table(model, scan), candidate_table(model, scan, rows)


def image_caption(pair: pd.Series, side: str) -> list[str]:
    return [
        f"{pair[f'source_{side}']}  {pair[f'split_{side}']}",
        str(pair[f"image_id_{side}"]),
        str(pair[f"diagnosis_{side}"]),
    ]


def draw_pair(sheet: Image.Image, draw: ImageDraw.ImageDraw, pair: pd.Series, x: int, y: int) -> None:
    font = ImageFont.load_default(size=FONT_SIZE)
    draw.text((x, y), f"#{pair['rank']}  similarity {pair['similarity']:.4f}", fill="#191919", font=font)
    for offset, side in enumerate(["a", "b"]):
        left = x + offset * (TILE + IMAGE_GAP)
        for line, text in enumerate(image_caption(pair, side), 1):
            draw.text((left, y + line * LINE_HEIGHT), text, fill="#666666", font=font)
        with Image.open(output_path(pair[f"source_{side}"], pair[f"image_id_{side}"])) as image:
            tile = ImageOps.pad(image.convert("RGB"), (TILE, TILE), color="white")
        sheet.paste(tile, (left, y + TEXT_LINES * LINE_HEIGHT))


def save_contact_sheet(pairs: pd.DataFrame, target: Path) -> None:
    pair_width = 2 * TILE + IMAGE_GAP
    pair_height = TEXT_LINES * LINE_HEIGHT + TILE
    sheet_rows = math.ceil(len(pairs) / SHEET_COLUMNS)
    sheet = Image.new(
        "RGB",
        (SHEET_COLUMNS * (pair_width + PAIR_GAP) + PAIR_GAP, sheet_rows * (pair_height + PAIR_GAP) + PAIR_GAP),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    for index, (_, pair) in enumerate(pairs.iterrows()):
        x = PAIR_GAP + (index % SHEET_COLUMNS) * (pair_width + PAIR_GAP)
        y = PAIR_GAP + (index // SHEET_COLUMNS) * (pair_height + PAIR_GAP)
        draw_pair(sheet, draw, pair, x, y)
    sheet.save(target)


def save_contact_sheets(candidates: pd.DataFrame) -> None:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    for model, model_candidates in candidates.groupby("model"):
        for first_rank in SHEET_START_RANKS:
            last_rank = first_rank + PAIRS_PER_SHEET - 1
            pairs = model_candidates[model_candidates["rank"].between(first_rank, last_rank)]
            if pairs.empty:
                continue
            target = SHEETS_DIR / f"{model}_ranks_{first_rank:04d}-{last_rank:04d}.png"
            save_contact_sheet(pairs, target)
            print(f"Wrote {target.relative_to(REPO_ROOT).as_posix()}")


def print_rank_similarity(candidates: pd.DataFrame) -> None:
    print("\nSimilarity at rank")
    by_rank = candidates[candidates["rank"].isin(REPORTED_RANKS)]
    print(by_rank.pivot(index="rank", columns="model", values="similarity").round(4).to_string())


def main() -> None:
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available; similarities are computed on the GPU only")

    used = load_used()
    results = [find_candidates(model, used) for model in sorted(MODELS)]
    counts, same_group, candidates = (pd.concat(tables, ignore_index=True) for tables in zip(*results))

    counts.to_csv(COUNTS_PATH, index=False)
    same_group.to_csv(SAME_GROUP_PATH, index=False)
    candidates.to_csv(CANDIDATES_PATH, index=False)

    print("\nDifferent-group pairs at or above each threshold")
    print(counts.to_string(index=False))
    print("\nSame-group similarity")
    print(same_group.to_string(index=False))
    print_rank_similarity(candidates)

    print()
    for path in [COUNTS_PATH, SAME_GROUP_PATH, CANDIDATES_PATH]:
        print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()}")
    save_contact_sheets(candidates)


if __name__ == "__main__":
    main()
