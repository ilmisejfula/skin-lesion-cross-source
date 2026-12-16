"""Verify near-duplicate candidates that involve val or test images with SIFT matching; nothing is removed."""

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from build_metadata import REPO_ROOT
from embed import DEVICE, MODELS, SOURCES, VECTORS_DIR
from find_near_duplicates import (
    CANDIDATES_PATH,
    CHUNK_ROWS,
    FONT_SIZE,
    IMAGE_GAP,
    LINE_HEIGHT,
    PAIR_COLUMNS,
    PAIR_GAP,
    PAIRS_PER_SHEET,
    SHEET_COLUMNS,
    SHEETS_DIR,
    TEXT_LINES,
    image_caption,
    load_used,
    load_vectors,
)
from standardize_images import output_path

VERIFIED_PATH = VECTORS_DIR / "near_duplicate_verified.csv"
REVIEW_PATH = VECTORS_DIR / "near_duplicate_review.csv"
FEATURES_DIR = REPO_ROOT / "cache" / "sift"

EVALUATION_SPLITS = ["val", "test"]
NEIGHBOURS = 5
LONGER_SIDE = 512
MAX_KEYPOINTS = 1000
CONTRAST_THRESHOLD = 0.01
RATIO = 0.75
RANSAC_THRESHOLD = 4.0
MIN_MATCHES = 4
RANDOM_SEED = 0
CELL_SIZE = 8
MIN_SCALE = 0.2
MAX_SCALE = 5.0
DISTINCT_THRESHOLDS = [8, 10, 12, 15, 20, 30, 50, 100]
CONTROL_RANKS = 13
IDENTICAL_MIN_SHARE = 0.99
IDENTICAL_MIN_INLIERS = 900
REVIEW_MIN_DISTINCT = 10
REVIEW_MAX_PAIRS = 160
REVIEW_TILE = 300
# The review sheets use two header lines: number and match scores, then geometry and similarity.
SHEET_TEXT_LINES = TEXT_LINES + 1
PROGRESS_EVERY = 5000
MATCH_COLUMNS = [
    "distinct_inliers",
    "inlier_share",
    "inliers",
    "matches",
    "keypoints_a",
    "keypoints_b",
    "scale",
    "rotation",
    "translation_x",
    "translation_y",
]
SIMILARITY_COLUMNS = [f"{model}_similarity" for model in sorted(MODELS)]

# Memory-mapped SIFT features, opened once in each worker process.
_features: dict[str, np.ndarray] = {}


def init_worker(features_dir: Path | None = None) -> None:
    cv2.setNumThreads(1)
    if features_dir is not None:
        for name in ["points", "descriptors", "offsets"]:
            _features[name] = np.load(features_dir / f"{name}.npy", mmap_mode="r")


def read_resized(path: Path, flags: int) -> np.ndarray:
    """Read an image and resize it so that its longer side is LONGER_SIDE, the frame of all keypoints."""
    image = cv2.imread(str(path), flags)
    scale = LONGER_SIDE / max(image.shape[:2])
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def sift_features(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return keypoint coordinates and descriptors of the resized grayscale image."""
    gray = read_resized(path, cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create(nfeatures=MAX_KEYPOINTS, contrastThreshold=CONTRAST_THRESHOLD)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    points = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float32).reshape(-1, 2)
    # SIFT descriptor values are integers from 0 to 255, so uint8 storage is lossless.
    descriptors = np.zeros((0, 128), np.uint8) if descriptors is None else descriptors.astype(np.uint8)
    return points, descriptors


def stored_features(image: int) -> tuple[np.ndarray, np.ndarray]:
    start, end = _features["offsets"][image], _features["offsets"][image + 1]
    return _features["points"][start:end], np.asarray(_features["descriptors"][start:end], dtype=np.float32)


def unique_targets(matches: list[cv2.DMatch]) -> list[cv2.DMatch]:
    """Keep the closest match for each keypoint of the second image."""
    best: dict[int, cv2.DMatch] = {}
    for match in matches:
        if match.trainIdx not in best or match.distance < best[match.trainIdx].distance:
            best[match.trainIdx] = match
    return list(best.values())


def occupied_cells(points: np.ndarray) -> int:
    return len(np.unique(np.floor(points / CELL_SIZE).astype(np.int64), axis=0))


def match_pair(pair: tuple[int, int]) -> dict[str, float]:
    """Match a pair and describe the RANSAC transform from the first image to the second."""
    points_a, descriptors_a = stored_features(pair[0])
    points_b, descriptors_b = stored_features(pair[1])
    result = {
        "keypoints_a": len(points_a),
        "keypoints_b": len(points_b),
        "matches": 0,
        "inliers": 0,
        "distinct_inliers": 0,
        "scale": np.nan,
        "rotation": np.nan,
        "translation_x": np.nan,
        "translation_y": np.nan,
    }
    if len(descriptors_a) < 2 or len(descriptors_b) < 2:
        return result

    cv2.setRNGSeed(RANDOM_SEED)
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(descriptors_a, descriptors_b, k=2)
    good = [first for first, second in (m for m in matches if len(m) == 2) if first.distance < RATIO * second.distance]
    result["matches"] = len(good)
    good = unique_targets(good)
    if len(good) < MIN_MATCHES:
        return result

    source = points_a[[match.queryIdx for match in good]]
    target = points_b[[match.trainIdx for match in good]]
    transform, inlier_mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESHOLD
    )
    if transform is None:
        return result

    inliers = inlier_mask.ravel().astype(bool)
    # A partial affine transform is [[a, -c, tx], [c, a, ty]].
    a, c = transform[0, 0], transform[1, 0]
    scale = float(np.hypot(a, c))
    result.update(
        inliers=int(inliers.sum()),
        scale=scale,
        rotation=float(np.degrees(np.arctan2(c, a))),
        translation_x=float(transform[0, 2]),
        translation_y=float(transform[1, 2]),
    )
    if MIN_SCALE <= scale <= MAX_SCALE:
        result["distinct_inliers"] = min(occupied_cells(source[inliers]), occupied_cells(target[inliers]))
    return result


def load_normalized(model: str, used: pd.DataFrame) -> tuple[pd.DataFrame, torch.Tensor]:
    rows, embeddings = load_vectors(model, used)
    return rows, torch.nn.functional.normalize(torch.from_numpy(embeddings).to(DEVICE), dim=1)


def nearest_pairs(rows: pd.DataFrame, vectors: torch.Tensor) -> pd.DataFrame:
    """Return the NEIGHBOURS most similar different-group images of every val or test image, as unordered pairs."""
    group_codes, _ = pd.factorize(rows["source"] + "/" + rows["group_id"])
    groups = torch.from_numpy(group_codes.astype(np.int64)).to(DEVICE)
    queries = torch.from_numpy(np.flatnonzero(rows["split"].isin(EVALUATION_SPLITS).to_numpy())).to(DEVICE)
    positions = torch.arange(len(vectors), device=DEVICE)

    found = []
    for start in range(0, len(queries), CHUNK_ROWS):
        query = queries[start : start + CHUNK_ROWS]
        same_group = (groups[query, None] == groups[None, :]) & (groups[query, None] >= 0)
        excluded = same_group | (positions[None, :] == query[:, None])
        similarity = (vectors[query] @ vectors.T).masked_fill(excluded, -2)
        neighbours = similarity.topk(NEIGHBOURS, dim=1).indices
        found.append(torch.stack([query[:, None].expand_as(neighbours), neighbours], dim=-1).reshape(-1, 2).cpu())

    index = torch.cat(found).numpy()
    image_ids = rows["image_id"].to_numpy()
    a, b = image_ids[index[:, 0]], image_ids[index[:, 1]]
    return pd.DataFrame({"image_id_a": np.where(a < b, a, b), "image_id_b": np.where(a < b, b, a)})


def pair_similarity(rows: pd.DataFrame, vectors: torch.Tensor, pairs: pd.DataFrame) -> np.ndarray:
    position = pd.Series(np.arange(len(rows)), index=rows["image_id"])
    a = torch.from_numpy(position[pairs["image_id_a"]].to_numpy()).to(DEVICE)
    b = torch.from_numpy(position[pairs["image_id_b"]].to_numpy()).to(DEVICE)
    return (vectors[a] * vectors[b]).sum(dim=1).cpu().numpy()


def candidate_pairs(used: pd.DataFrame) -> pd.DataFrame:
    """Merge the nearest pairs of all models and add the similarity of every pair under each model."""
    normalized = {model: load_normalized(model, used) for model in sorted(MODELS)}
    pairs = pd.concat([nearest_pairs(*normalized[model]) for model in normalized], ignore_index=True)
    pairs = pairs.drop_duplicates().reset_index(drop=True)
    for model, (rows, vectors) in normalized.items():
        pairs[f"{model}_similarity"] = pair_similarity(rows, vectors, pairs)
    return pairs


def write_features(paths: list[Path], workers: int) -> None:
    """Compute SIFT features once per image and store them for memory-mapped reading by the workers."""
    points, descriptors = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for done, (image_points, image_descriptors) in enumerate(pool.map(sift_features, paths, chunksize=32), 1):
            points.append(image_points)
            descriptors.append(image_descriptors)
            if done % PROGRESS_EVERY == 0:
                print(f"features: {done} / {len(paths)} images", flush=True)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.save(FEATURES_DIR / "points.npy", np.concatenate(points))
    np.save(FEATURES_DIR / "descriptors.npy", np.concatenate(descriptors))
    np.save(FEATURES_DIR / "offsets.npy", np.concatenate([[0], np.cumsum([len(p) for p in points])]))


def verify_pairs(pairs: pd.DataFrame, image_ids: list[str], workers: int) -> pd.DataFrame:
    """Return the match results per pair, with inlier_share (0 when an image has no keypoints)."""
    position = {image_id: index for index, image_id in enumerate(image_ids)}
    tasks = [(position[a], position[b]) for a, b in zip(pairs["image_id_a"], pairs["image_id_b"])]
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(FEATURES_DIR,)) as pool:
        for done, result in enumerate(pool.map(match_pair, tasks, chunksize=64), 1):
            results.append(result)
            if done % PROGRESS_EVERY == 0:
                print(f"matching: {done} / {len(tasks)} pairs", flush=True)

    matched = pd.DataFrame(results, index=pairs.index)
    fewer_keypoints = matched[["keypoints_a", "keypoints_b"]].min(axis=1)
    matched["inlier_share"] = (matched["inliers"] / fewer_keypoints.where(fewer_keypoints > 0)).fillna(0)
    return matched


def source_combination(source_a: str, source_b: str) -> str:
    return " / ".join(sorted([source_a, source_b], key=SOURCES.index))


def verified_table(pairs: pd.DataFrame, used: pd.DataFrame) -> pd.DataFrame:
    details = used.set_index("image_id")[[column for column in PAIR_COLUMNS if column != "image_id"]]
    first = details.loc[pairs["image_id_a"]].add_suffix("_a").reset_index(names="image_id_a")
    second = details.loc[pairs["image_id_b"]].add_suffix("_b").reset_index(names="image_id_b")
    scores = pairs[[*MATCH_COLUMNS, *SIMILARITY_COLUMNS]]
    table = pd.concat([scores, first, second], axis=1)
    table = table.sort_values(["distinct_inliers", "inlier_share"], ascending=False, ignore_index=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    columns = [f"{column}_{side}" for side in ["a", "b"] for column in PAIR_COLUMNS]
    return table[["rank", *MATCH_COLUMNS, *SIMILARITY_COLUMNS, *columns]]


def print_distinct_counts(verified: pd.DataFrame) -> None:
    combination = [source_combination(a, b) for a, b in zip(verified["source_a"], verified["source_b"])]
    counts = pd.DataFrame(
        {
            f">= {threshold}": (verified["distinct_inliers"] >= threshold).groupby(combination).sum()
            for threshold in DISTINCT_THRESHOLDS
        }
    )
    print("\nPairs with at least this many distinct_inliers")
    print(counts.to_string())


def print_control(verified: pd.DataFrame) -> None:
    candidates = pd.read_csv(CANDIDATES_PATH)
    control = candidates[(candidates["model"] == "dinov2") & (candidates["rank"] <= CONTROL_RANKS)]
    lookup = {frozenset([row.image_id_a, row.image_id_b]): row for row in verified.itertuples()}
    print(f"\nControl: dinov2 near-duplicate candidates with rank 1 to {CONTROL_RANKS}")
    for row in control.itertuples():
        match = lookup.get(frozenset([row.image_id_a, row.image_id_b]))
        pair = f"{row.image_id_a} - {row.image_id_b}"
        if match is None:
            print(f"  candidate rank {row.rank}: {pair} MISSING from the verified candidates")
        else:
            print(
                f"  candidate rank {row.rank}: {pair} verified rank {match.rank}, "
                f"distinct_inliers {match.distinct_inliers}, inliers {match.inliers}, "
                f"scale {match.scale:.3f}, rotation {match.rotation:.1f}"
            )


def review_candidates(verified: pd.DataFrame) -> pd.DataFrame:
    """Pairs with enough distinct inliers, without identical photos, in ranking order."""
    identical = (verified["inlier_share"] >= IDENTICAL_MIN_SHARE) & (verified["inliers"] >= IDENTICAL_MIN_INLIERS)
    return verified[~identical & (verified["distinct_inliers"] >= REVIEW_MIN_DISTINCT)]


def print_review(review: pd.DataFrame) -> None:
    details = [f"{column}_{side}" for column in ["image_id", "group_id", "split", "diagnosis"] for side in "ab"]
    columns = ["number", "distinct_inliers", "inliers", "scale", "rotation", "dinov2_similarity", *details]
    print(f"\nReview set: {len(review)} pairs")
    print(review[columns].round(4).to_string(index=False))


def aligned_tiles(pair: pd.Series) -> list[Image.Image]:
    """Return the first image warped into the frame of the second, and the second image, as tiles."""
    second = read_resized(output_path(pair["source_b"], pair["image_id_b"]), cv2.IMREAD_COLOR)
    first = read_resized(output_path(pair["source_a"], pair["image_id_a"]), cv2.IMREAD_COLOR)
    radians = np.radians(pair["rotation"])
    a, c = pair["scale"] * np.cos(radians), pair["scale"] * np.sin(radians)
    transform = np.array([[a, -c, pair["translation_x"]], [c, a, pair["translation_y"]]])
    warped = cv2.warpAffine(first, transform, (second.shape[1], second.shape[0]), borderValue=(255, 255, 255))
    return [
        ImageOps.pad(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (REVIEW_TILE, REVIEW_TILE), color="white")
        for image in [warped, second]
    ]


def draw_review_pair(sheet: Image.Image, draw: ImageDraw.ImageDraw, pair: pd.Series, x: int, y: int) -> None:
    font = ImageFont.load_default(size=FONT_SIZE)
    headers = [
        f"#{pair['number']}  distinct_inliers {pair['distinct_inliers']}  inliers {pair['inliers']}",
        f"scale {pair['scale']:.2f}  rotation {pair['rotation']:.1f} deg  dinov2 {pair['dinov2_similarity']:.3f}",
    ]
    for line, text in enumerate(headers):
        draw.text((x, y + line * LINE_HEIGHT), text, fill="#191919", font=font)
    for offset, (side, tile) in enumerate(zip(["a", "b"], aligned_tiles(pair))):
        left = x + offset * (REVIEW_TILE + IMAGE_GAP)
        for line, text in enumerate(image_caption(pair, side), len(headers)):
            draw.text((left, y + line * LINE_HEIGHT), text, fill="#666666", font=font)
        sheet.paste(tile, (left, y + SHEET_TEXT_LINES * LINE_HEIGHT))


def save_review_sheets(review: pd.DataFrame) -> None:
    pair_width = 2 * REVIEW_TILE + IMAGE_GAP
    pair_height = SHEET_TEXT_LINES * LINE_HEIGHT + REVIEW_TILE
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    for old_sheet in SHEETS_DIR.glob("review_*.png"):
        old_sheet.unlink()
    for sheet_number, first in enumerate(range(0, len(review), PAIRS_PER_SHEET), 1):
        pairs = review.iloc[first : first + PAIRS_PER_SHEET]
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
            draw_review_pair(sheet, draw, pair, x, y)
        target = SHEETS_DIR / f"review_{sheet_number:02d}.png"
        sheet.save(target)
        print(f"Wrote {target.relative_to(REPO_ROOT).as_posix()}")


def review() -> None:
    candidates = review_candidates(pd.read_csv(VERIFIED_PATH))
    print(f"\nPairs with at least {REVIEW_MIN_DISTINCT} distinct_inliers, identical photos left out: {len(candidates)}")
    review_pairs = candidates.head(REVIEW_MAX_PAIRS).reset_index(drop=True)
    review_pairs.insert(0, "number", np.arange(1, len(review_pairs) + 1))
    review_pairs.to_csv(REVIEW_PATH, index=False)
    print_review(review_pairs)
    print(f"\nWrote {REVIEW_PATH.relative_to(REPO_ROOT).as_posix()}")
    save_review_sheets(review_pairs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="number of worker processes")
    parser.add_argument(
        "--review-only", action="store_true", help=f"skip the computation and review {VERIFIED_PATH.name}"
    )
    return parser.parse_args()


def verify(workers: int) -> None:
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available; similarities are computed on the GPU only")
    start = time.perf_counter()

    used = load_used()
    pairs = candidate_pairs(used)
    print(f"Candidate pairs: {len(pairs)}")

    source_of = used.set_index("image_id")["source"]
    image_ids = sorted(set(pairs["image_id_a"]) | set(pairs["image_id_b"]))
    write_features([output_path(source_of[image_id], image_id) for image_id in image_ids], workers)
    pairs = pairs.join(verify_pairs(pairs, image_ids, workers))

    verified = verified_table(pairs, used)
    verified.to_csv(VERIFIED_PATH, index=False)

    print_distinct_counts(verified)
    print_control(verified)
    print(f"\nWrote {VERIFIED_PATH.relative_to(REPO_ROOT).as_posix()}")
    print(f"\nRun time: {time.perf_counter() - start:.0f} s")


def main() -> None:
    args = parse_args()
    if not args.review_only:
        verify(args.workers)
    review()


if __name__ == "__main__":
    main()
