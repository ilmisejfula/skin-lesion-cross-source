"""Extract the image files from verified raw zips into data/raw/<source>/extracted/."""

import argparse
import csv
import shutil
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CHUNK_SIZE = 1 << 20
NAMES_SHOWN = 10


@dataclass(frozen=True)
class Source:
    zips: list[str]
    metadata_file: str
    id_column: str
    # True if the metadata ids include the file extension, False if they are file stems.
    ids_include_extension: bool


SOURCES: dict[str, Source] = {
    "ham10000": Source(
        zips=["HAM10000_all_images.zip"],
        metadata_file="HAM10000_metadata",
        id_column="image_id",
        ids_include_extension=False,
    ),
    "pad_ufes_20": Source(
        zips=["images/imgs_part_1.zip", "images/imgs_part_2.zip", "images/imgs_part_3.zip"],
        metadata_file="metadata.csv",
        id_column="img_id",
        ids_include_extension=True,
    ),
}


def is_image_entry(info: zipfile.ZipInfo) -> bool:
    path = PurePosixPath(info.filename)
    return (
        not info.is_dir()
        and "__MACOSX" not in path.parts
        and not path.name.startswith("._")
        and path.suffix.lower() in IMAGE_SUFFIXES
    )


def check_unique_names(zip_paths: list[Path]) -> None:
    """Stop if two image entries would be written to the same flat file name."""
    names: Counter = Counter()
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path) as archive:
            names.update(PurePosixPath(info.filename).name for info in archive.infolist() if is_image_entry(info))
    duplicates = sorted(name for name, count in names.items() if count > 1)
    if duplicates:
        shown = ", ".join(duplicates[:NAMES_SHOWN])
        sys.exit(f"{len(duplicates)} image file names occur more than once in the zips: {shown}")


def extract_images(zip_paths: list[Path], out_dir: Path) -> tuple[int, int]:
    """Extract image entries flat into out_dir and return (extracted, skipped)."""
    extracted = skipped = 0
    for zip_path in zip_paths:
        print(f"{zip_path.name}: extracting", flush=True)
        with zipfile.ZipFile(zip_path) as archive:
            for info in filter(is_image_entry, archive.infolist()):
                target = out_dir / PurePosixPath(info.filename).name
                if target.is_file() and target.stat().st_size == info.file_size:
                    skipped += 1
                    continue
                part = target.with_name(target.name + ".part")
                with archive.open(info) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK_SIZE)
                part.replace(target)
                extracted += 1
    return extracted, skipped


def read_metadata_ids(path: Path, column: str) -> set[str]:
    with path.open(newline="", encoding="utf-8") as f:
        return {row[column] for row in csv.DictReader(f)}


def print_names(title: str, names: list[str]) -> None:
    print(f"{title + ':':<19} {len(names)}")
    for name in names[:NAMES_SHOWN]:
        print(f"  {name}")
    if len(names) > NAMES_SHOWN:
        print(f"  ... and {len(names) - NAMES_SHOWN} more")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=sorted(SOURCES))
    args = parser.parse_args()
    source = SOURCES[args.source]

    source_dir = RAW_DIR / args.source
    zip_paths = [source_dir / name for name in source.zips]
    metadata_path = source_dir / source.metadata_file
    absent = [path for path in [*zip_paths, metadata_path] if not path.is_file()]
    if absent:
        names = ", ".join(path.relative_to(REPO_ROOT).as_posix() for path in absent)
        sys.exit(f"Missing {names}. Run src/download_data.py --source {args.source} first.")

    out_dir = source_dir / "extracted"
    out_dir.mkdir(exist_ok=True)
    check_unique_names(zip_paths)
    extracted, skipped = extract_images(zip_paths, out_dir)

    images = [p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    folder_ids = {p.name if source.ids_include_extension else p.stem for p in images}
    metadata_ids = read_metadata_ids(metadata_path, source.id_column)
    missing = sorted(metadata_ids - folder_ids)
    extra = sorted(folder_ids - metadata_ids)

    print(f"\nFiles extracted:    {extracted}")
    print(f"Files skipped:      {skipped}")
    print(f"Images in folder:   {len(images)}")
    print(f"Metadata ids:       {len(metadata_ids)}")
    print_names("Missing", missing)
    print_names("Extra", extra)

    return 1 if missing or extra else 0


if __name__ == "__main__":
    sys.exit(main())
