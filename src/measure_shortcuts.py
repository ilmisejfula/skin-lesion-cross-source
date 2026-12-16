"""Measure dark image corners, a feature a model could use as a shortcut."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import REPO_ROOT
from standardize_images import output_path, print_errors, run_parallel

SHORTCUTS_PATH = REPO_ROOT / "data" / "clean" / "image_shortcuts.csv"
SUMMARY_PATH = REPO_ROOT / "results" / "A2_shortcuts.csv"
CACHE_DIR = REPO_ROOT / "cache"

CORNER_SIDE_SHARE = 0.05
DARK_CORNER_MAX_MEAN = 40
DARK_BORDER_MIN_CORNERS = 3

SOURCES = ["ham10000", "bcn20000", "pad_ufes_20"]
LABELS = ["benign", "malignant", "actinic_keratosis"]
SORT_ORDER = {name: rank for rank, name in enumerate([*SOURCES, *LABELS])}
SHORTCUT_COLUMNS = ["source", "image_id", "dark_corners", "has_dark_border"]

GRID_ROWS = 6
GRID_COLUMNS = 8
GRID_CELL = 160
GRID_SEED = 0
GRID_SOURCE = "bcn20000"
# File name: value of has_dark_border shown in the grid.
GRIDS = {
    "A2_border_flagged.png": True,
    "A2_border_not_flagged.png": False,
}


def count_dark_corners(gray: np.ndarray) -> int:
    side = max(1, round(CORNER_SIDE_SHARE * min(gray.shape)))
    corners = [gray[:side, :side], gray[:side, -side:], gray[-side:, :side], gray[-side:, -side:]]
    return int(sum(corner.mean() < DARK_CORNER_MAX_MEAN for corner in corners))


def measure_image(path: Path) -> dict[str, int]:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    return {"dark_corners": count_dark_corners(gray)}


def load_used() -> pd.DataFrame:
    columns = ["image_id", "source", "diagnosis", "benign_malignant", "exclude_reason"]
    table = pd.read_parquet(METADATA_PATH, columns=columns)
    used = table[table["exclude_reason"].isna()]
    label = used["benign_malignant"].mask(used["diagnosis"] == "actinic_keratosis", "actinic_keratosis")
    return used[["image_id", "source"]].assign(label=label)


def build_shortcuts(used: pd.DataFrame, results: dict[str, dict]) -> pd.DataFrame:
    shortcuts = pd.DataFrame(
        [{"source": row.source, "image_id": row.image_id, **results[row.image_id]} for row in used.itertuples()]
    )
    shortcuts["has_dark_border"] = shortcuts["dark_corners"] >= DARK_BORDER_MIN_CORNERS
    return shortcuts[SHORTCUT_COLUMNS].sort_values(["source", "image_id"])


def summarize(shortcuts: pd.DataFrame, used: pd.DataFrame) -> pd.DataFrame:
    labelled = shortcuts.merge(used[["image_id", "label"]], on="image_id")
    summary = (
        labelled.groupby(["source", "label"])
        .agg(images=("image_id", "size"), dark_border_share=("has_dark_border", "mean"))
        .reset_index()
    )
    return summary.sort_values(["source", "label"], key=lambda column: column.map(SORT_ORDER))


def save_grid(paths: list[Path], target: Path) -> None:
    sheet = Image.new("RGB", (GRID_COLUMNS * GRID_CELL, GRID_ROWS * GRID_CELL), "white")
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            tile = ImageOps.pad(image.convert("RGB"), (GRID_CELL, GRID_CELL), color="white")
        sheet.paste(tile, ((index % GRID_COLUMNS) * GRID_CELL, (index // GRID_COLUMNS) * GRID_CELL))
    sheet.save(target)


def save_check_grids(shortcuts: pd.DataFrame) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    for name, flagged in GRIDS.items():
        candidates = shortcuts[(shortcuts["source"] == GRID_SOURCE) & (shortcuts["has_dark_border"] == flagged)]
        sample = candidates.sample(n=min(GRID_ROWS * GRID_COLUMNS, len(candidates)), random_state=GRID_SEED)
        save_grid([output_path(GRID_SOURCE, image_id) for image_id in sample["image_id"]], CACHE_DIR / name)
        print(f"Wrote {(CACHE_DIR / name).relative_to(REPO_ROOT).as_posix()} ({len(sample)} images)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="number of worker processes")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    used = load_used()
    tasks = {row.image_id: (output_path(row.source, row.image_id),) for row in used.itertuples()}
    results, errors = run_parallel(measure_image, tasks, args.workers, "measure")
    if errors:
        print_errors(errors)
        return 1

    shortcuts = build_shortcuts(used, results)
    shortcuts.to_csv(SHORTCUTS_PATH, index=False)
    summary = summarize(shortcuts, used)
    summary.to_csv(SUMMARY_PATH, index=False)

    print(f"\n{summary.to_string(index=False)}\n")
    print(f"Wrote {SHORTCUTS_PATH.relative_to(REPO_ROOT).as_posix()}")
    print(f"Wrote {SUMMARY_PATH.relative_to(REPO_ROOT).as_posix()}")
    save_check_grids(shortcuts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
