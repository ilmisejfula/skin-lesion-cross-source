"""Write every used image as an RGB JPEG with the shorter side at most 512 px to data/clean/images/<source>/."""

import argparse
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import ExifTags, Image, ImageOps

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import REPO_ROOT, examples, require

IMAGES_DIR = REPO_ROOT / "data" / "clean" / "images"
CHECK_PATH = REPO_ROOT / "data" / "clean" / "images_check.csv"
MAX_SHORT_SIDE = 512
JPEG_OPTIONS = {"format": "JPEG", "quality": 95, "subsampling": 0}
SAMPLE_SEED = 0
PROGRESS_EVERY = 1000
PART_SUFFIX = ".part"


def output_path(source: str, image_id: str) -> Path:
    return IMAGES_DIR / source / f"{image_id}.jpg"


def has_alpha(image: Image.Image) -> bool:
    return image.mode in {"RGBA", "LA", "PA"} or "transparency" in image.info


def is_transparent(image: Image.Image) -> bool:
    """Return True if any pixel is not fully opaque."""
    return has_alpha(image) and image.convert("RGBA").getchannel("A").getextrema()[0] < 255


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB, compositing an alpha channel on a white background."""
    if not has_alpha(image):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def shrink(image: Image.Image) -> Image.Image:
    """Resize so the shorter side is MAX_SHORT_SIDE, keeping the aspect ratio; never enlarge."""
    scale = MAX_SHORT_SIDE / min(image.size)
    if scale >= 1:
        return image
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.LANCZOS)


def standardize(raw_path: Path, target: Path) -> None:
    with Image.open(raw_path) as raw:
        image = to_rgb(ImageOps.exif_transpose(raw))
    part = target.with_name(target.name + PART_SUFFIX)
    shrink(image).save(part, **JPEG_OPTIONS)
    part.replace(target)


def inspect_image(raw_path: Path, target: Path) -> dict[str, object]:
    """Describe the raw image and verify that the output decodes fully and meets the format."""
    with Image.open(raw_path) as raw:
        raw_info = {
            "raw_width": raw.width,
            "raw_height": raw.height,
            "raw_mode": raw.mode,
            "exif_rotated": raw.getexif().get(ExifTags.Base.Orientation, 1) != 1,
            "transparent": is_transparent(raw),
        }
    with Image.open(target) as image:
        image.load()
        width, height, mode = image.width, image.height, image.mode
    require(mode == "RGB", f"output mode is {mode}, expected RGB")
    require(min(width, height) <= MAX_SHORT_SIDE, f"output is {width}x{height}, shorter side above {MAX_SHORT_SIDE}")
    return raw_info | {"width": width, "height": height, "bytes": target.stat().st_size}


def run_parallel(
    function: Callable, tasks: dict[str, tuple], workers: int, label: str
) -> tuple[dict[str, object], dict[str, str]]:
    """Run function(*args) for every task and return (results, errors), both keyed by image_id."""
    results: dict[str, object] = {}
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, *args): image_id for image_id, args in tasks.items()}
        for done, future in enumerate(as_completed(futures), 1):
            image_id = futures[future]
            try:
                results[image_id] = future.result()
            except Exception as error:  # one broken image must not stop the run
                errors[image_id] = f"{type(error).__name__}: {error}"
            if done % PROGRESS_EVERY == 0:
                print(f"{label}: {done} / {len(futures)} images", flush=True)
    return results, errors


def tasks_for(rows: pd.DataFrame) -> dict[str, tuple[Path, Path]]:
    return {
        row.image_id: (REPO_ROOT / row.raw_path, output_path(row.source, row.image_id))
        for row in rows.itertuples()
    }


def load_used() -> pd.DataFrame:
    table = pd.read_parquet(METADATA_PATH, columns=["image_id", "source", "raw_path", "exclude_reason"])
    return table[table["exclude_reason"].isna()].drop(columns="exclude_reason")


def prepare_output_dirs(sources: list[str]) -> None:
    for part in IMAGES_DIR.rglob(f"*{PART_SUFFIX}"):
        part.unlink()  # left by an interrupted run
    for source in sources:
        (IMAGES_DIR / source).mkdir(parents=True, exist_ok=True)


def check_file_set(used: pd.DataFrame) -> None:
    expected = {output_path(row.source, row.image_id) for row in used.itertuples()}
    actual = {path for path in IMAGES_DIR.rglob("*") if path.is_file()}
    missing = sorted(path.relative_to(IMAGES_DIR).as_posix() for path in expected - actual)
    extra = sorted(path.relative_to(IMAGES_DIR).as_posix() for path in actual - expected)
    require(not missing, f"{len(missing)} output images are missing: {examples(missing)}")
    require(not extra, f"{len(extra)} unexpected files in {IMAGES_DIR.relative_to(REPO_ROOT).as_posix()}: {examples(extra)}")


def check_outputs(used: pd.DataFrame, workers: int) -> dict[str, str]:
    """Verify all outputs, write images_check.csv and print the summary; return the errors."""
    check_file_set(used)
    results, errors = run_parallel(inspect_image, tasks_for(used), workers, "check")
    if errors:
        return errors

    check = pd.DataFrame(
        [{"source": row.source, "image_id": row.image_id, **results[row.image_id]} for row in used.itertuples()]
    ).sort_values(["source", "image_id"])
    check.to_csv(CHECK_PATH, index=False)
    print_check_summary(check)
    print(f"\nWrote {CHECK_PATH.relative_to(REPO_ROOT).as_posix()}")
    return {}


def print_check_summary(check: pd.DataFrame) -> None:
    resized = check[["raw_width", "raw_height"]].min(axis=1) > MAX_SHORT_SIDE
    summary = check.assign(resized=resized).groupby("source").agg(
        images=("image_id", "size"),
        size_gb=("bytes", lambda b: round(b.sum() / 1e9, 3)),
        width_min=("width", "min"),
        width_max=("width", "max"),
        height_min=("height", "min"),
        height_max=("height", "max"),
        resized=("resized", "sum"),
        exif_rotated=("exif_rotated", "sum"),
        transparent=("transparent", "sum"),
    )
    print("\nOutputs per source")
    print(summary.to_string())
    print("\nraw_mode per source")
    print(pd.crosstab(check["raw_mode"], check["source"]).to_string())


def print_errors(errors: dict[str, str]) -> None:
    print(f"\n{len(errors)} images failed:", file=sys.stderr)
    for image_id, error in sorted(errors.items()):
        print(f"  {image_id}: {error}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, help="number of worker processes")
    parser.add_argument("--limit", type=int, help="process a random sample of this many images, for timing")
    parser.add_argument("--overwrite", action="store_true", help="also process images whose output exists")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    used = load_used()
    if args.limit is not None:
        used = used.sample(n=min(args.limit, len(used)), random_state=SAMPLE_SEED)

    prepare_output_dirs(sorted(used["source"].unique()))
    tasks = tasks_for(used)
    if not args.overwrite:
        tasks = {image_id: paths for image_id, paths in tasks.items() if not paths[1].exists()}

    start = time.perf_counter()
    _, errors = run_parallel(standardize, tasks, args.workers, "standardize")
    elapsed = time.perf_counter() - start
    processed = len(tasks) - len(errors)
    print(f"\nImages processed: {processed}")
    print(f"Images skipped:   {len(used) - len(tasks)}")
    print(f"Elapsed seconds:  {elapsed:.1f}")
    print(f"Images per second: {processed / elapsed if elapsed else 0:.1f}")

    if not errors and args.limit is None:
        errors = check_outputs(used, args.workers)
    if errors:
        print_errors(errors)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
