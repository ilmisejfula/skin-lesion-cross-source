"""Download raw datasets into data/raw/<source>/, or verify manual downloads there, and record checksums."""

import argparse
import csv
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from http.client import HTTPException, HTTPResponse
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.csv"
MANIFEST_FIELDS = [
    "source",
    "file",
    "size_bytes",
    "md5",
    "expected_size_bytes",
    "expected_md5",
    "size_match",
    "md5_match",
    "downloaded_at",
]
IMAGE_CHECK_FIELDS = ["isic_id", "file", "size_bytes", "api_size_bytes", "md5", "etag", "check_method", "match"]
MD5_PATTERN = re.compile(r"[0-9a-fA-F]{32}")
CHUNK_SIZE = 1 << 20
MB = 1_000_000
USER_AGENT = "skin-lesion-cross-source-downloader"

ISIC_SEARCH_URL = "https://api.isic-archive.com/api/v2/images/search/"
ISIC_PAGE_SIZE = 100
IMAGE_WORKERS = 8

PAD_UFES_20_PAGE = "https://doi.org/10.17632/zr7vgbcyr2.1"
NAMES_SHOWN = 10


@dataclass(frozen=True)
class RemoteFile:
    label: str
    url: str
    size_bytes: int
    md5: str
    # If True, the local file name comes from the Content-Disposition header instead of the label.
    name_from_header: bool = False


HAM10000_FILES = [
    RemoteFile(
        label="HAM10000_all_images.zip",
        url="https://zenodo.org/records/17702692/files/HAM10000_all_images.zip?download=1",
        size_bytes=2775328980,
        md5="be2f7a35ad532be30ad928a9fef6d008",
    ),
    RemoteFile(
        label="HAM10000_metadata",
        url="https://dataverse.harvard.edu/api/access/datafile/4338392?format=original",
        size_bytes=690218,
        md5="8f85fb1aa29d80a2797247e434deb79d",
        name_from_header=True,
    ),
]


def open_url(url: str, method: str = "GET") -> HTTPResponse:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method=method)
    return urllib.request.urlopen(request)


def part_path(target: Path) -> Path:
    """Return the .part path for target, removing a leftover from an interrupted download."""
    part = target.with_name(target.name + ".part")
    part.unlink(missing_ok=True)
    return part


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_row(source: str, path: Path, md5: str, expected: RemoteFile | None) -> dict[str, object]:
    """Build a manifest row; the expected and match columns stay empty when nothing is published."""
    stat = path.stat()
    row: dict[str, object] = {
        "source": source,
        "file": path.name,
        "size_bytes": stat.st_size,
        "md5": md5,
        "expected_size_bytes": "",
        "expected_md5": "",
        "size_match": "",
        "md5_match": "",
        "downloaded_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
    }
    if expected is not None:
        row.update(
            expected_size_bytes=expected.size_bytes,
            expected_md5=expected.md5,
            size_match=stat.st_size == expected.size_bytes,
            md5_match=md5 == expected.md5,
        )
    return row


def update_manifest(row: dict[str, object]) -> None:
    """Insert or replace the manifest row for (source, file), keeping the order of other rows."""
    rows: dict[tuple[str, str], dict[str, object]] = {}
    if MANIFEST_PATH.is_file():
        with MANIFEST_PATH.open(newline="") as f:
            rows = {(r["source"], r["file"]): r for r in csv.DictReader(f)}
    rows[(str(row["source"]), str(row["file"]))] = row

    with MANIFEST_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())


# Sources with a fixed list of files and published checksums.


def verified_md5(path: Path, remote: RemoteFile) -> str | None:
    """Return the MD5 of an existing file if it matches the expected value, else None."""
    if not path.is_file():
        return None
    md5 = md5sum(path)
    if md5 != remote.md5:
        return None
    print(f"{path.name}: already present with matching MD5, skipping")
    return md5


def header_filename(response: HTTPResponse, remote: RemoteFile) -> str:
    name = response.headers.get_filename()
    if not name:
        sys.exit(f"{remote.label}: response has no file name in its Content-Disposition header")
    return Path(name).name


def stream_to_file(response: HTTPResponse, target: Path, expected_size: int) -> str:
    """Write the response body to target via a .part file and return its MD5."""
    part = part_path(target)
    digest = hashlib.md5()
    done = 0
    with part.open("wb") as f:
        while chunk := response.read(CHUNK_SIZE):
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            print(f"\r{target.name}: {done / MB:,.1f} / {expected_size / MB:,.1f} MB", end="", flush=True)
    print()
    part.replace(target)
    return digest.hexdigest()


def fetch(remote: RemoteFile, dest_dir: Path) -> tuple[Path, str]:
    target = dest_dir / remote.label
    if not remote.name_from_header and (md5 := verified_md5(target, remote)):
        return target, md5

    with open_url(remote.url) as response:
        if remote.name_from_header:
            target = dest_dir / header_filename(response, remote)
            if md5 := verified_md5(target, remote):
                return target, md5
        md5 = stream_to_file(response, target, remote.size_bytes)
    return target, md5


def print_file_summary(rows: list[dict[str, object]]) -> None:
    width = max(len("file"), *(len(str(r["file"])) for r in rows))
    print(f"\n{'file':<{width}}  size_match  md5_match")
    for r in rows:
        print(f"{r['file']!s:<{width}}  {r['size_match']!s:<10}  {r['md5_match']}")


def download_files(source: str, files: list[RemoteFile]) -> bool:
    dest_dir = RAW_DIR / source
    dest_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for remote in files:
        path, md5 = fetch(remote, dest_dir)
        row = manifest_row(source, path, md5, remote)
        update_manifest(row)
        rows.append(row)

    print_file_summary(rows)
    return all(r["size_match"] and r["md5_match"] for r in rows)


# Sources hosted as ISIC Archive collections.


def get_json(url: str) -> dict:
    with open_url(url) as response:
        return json.load(response)


def response_validators(response: HTTPResponse) -> tuple[str, int | None]:
    """Return the unquoted ETag (empty if missing) and the Content-Length of a response."""
    etag = (response.headers.get("ETag") or "").strip('"')
    length = response.headers.get("Content-Length")
    return etag, int(length) if length else None


def check_result(path: Path, md5: str, etag: str, content_length: int | None) -> dict[str, object]:
    """Compare a file with its ETag if that is a plain MD5, otherwise with the Content-Length."""
    size = path.stat().st_size
    if MD5_PATTERN.fullmatch(etag):
        method, match = "md5", md5 == etag.lower()
    else:
        method, match = "size", size == content_length
    return {"size_bytes": size, "md5": md5, "etag": etag, "check_method": method, "match": match}


def check_existing(target: Path, url: str) -> dict[str, object] | None:
    """Check an existing file against the headers of a HEAD request; None if the request fails."""
    try:
        with open_url(url, method="HEAD") as response:
            etag, length = response_validators(response)
    except (OSError, HTTPException):
        return None
    return check_result(target, md5sum(target), etag, length)


def download_checked(target: Path, url: str) -> dict[str, object]:
    part = part_path(target)
    digest = hashlib.md5()
    with open_url(url) as response, part.open("wb") as f:
        etag, length = response_validators(response)
        while chunk := response.read(CHUNK_SIZE):
            f.write(chunk)
            digest.update(chunk)
    part.replace(target)
    return check_result(target, digest.hexdigest(), etag, length)


def download_image(record: dict, images_dir: Path) -> dict[str, object]:
    """Download one ISIC image unless the existing file passes its check, and return its check row."""
    full = record["files"]["full"]
    url = full["url"]
    target = images_dir / (record["isic_id"] + Path(urllib.parse.urlparse(url).path).suffix)
    row = {"isic_id": record["isic_id"], "file": target.name, "api_size_bytes": full["size"]}

    result = check_existing(target, url) if target.is_file() else None
    if result is None or not result["match"]:
        try:
            result = download_checked(target, url)
        except (OSError, HTTPException) as error:
            print(f"{record['isic_id']}: download failed: {error}", file=sys.stderr)
            result = {"size_bytes": "", "md5": "", "etag": "", "check_method": "download_failed", "match": False}
    return row | result


def download_isic_collection(source: str, collection_id: int) -> bool:
    source_dir = RAW_DIR / source
    images_dir = source_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = source_dir / "metadata.jsonl"

    url: str | None = f"{ISIC_SEARCH_URL}?collections={collection_id}&limit={ISIC_PAGE_SIZE}"
    api_count = None
    records_saved = 0
    licenses: Counter = Counter()
    check_methods: Counter = Counter()
    matches: Counter = Counter()

    with (
        part_path(metadata_path).open("w", encoding="utf-8", newline="\n") as metadata,
        (source_dir / "images_check.csv").open("w", newline="") as checks_file,
        ThreadPoolExecutor(max_workers=IMAGE_WORKERS) as pool,
    ):
        checks_writer = csv.DictWriter(checks_file, fieldnames=IMAGE_CHECK_FIELDS)
        checks_writer.writeheader()
        while url:
            page = get_json(url)
            if api_count is None:
                api_count = page["count"]
            records = page["results"]
            for record in records:
                metadata.write(json.dumps(record, ensure_ascii=False) + "\n")
                licenses[record.get("copyright_license")] += 1
            records_saved += len(records)

            # Image URLs are signed and may expire, so each page is downloaded before the next is listed.
            for check in pool.map(partial(download_image, images_dir=images_dir), records):
                checks_writer.writerow(check)
                check_methods[check["check_method"]] += 1
                matches[check["match"]] += 1
            checks_file.flush()
            print(f"{records_saved} / {api_count} records, {matches[False]} images failed", flush=True)
            url = page["next"]

    metadata_path.with_name(metadata_path.name + ".part").replace(metadata_path)
    update_manifest(manifest_row(source, metadata_path, md5sum(metadata_path), None))

    print(f"\nAPI count:      {api_count}")
    print(f"Records saved:  {records_saved}")
    print(f"Images ok:      {matches[True]}")
    print(f"Images failed:  {matches[False]}")
    for title, counter in [
        ("Images per check_method", check_methods),
        ("Images per match", matches),
        ("Records per copyright_license", licenses),
    ]:
        print(f"{title}:")
        for value, count in counter.most_common():
            print(f"  {value}: {count}")

    return records_saved == api_count and matches[False] == 0


# Sources downloaded by hand and only verified here.


def inspect_zip(path: Path) -> tuple[str | None, list[str]]:
    """Run the CRC test and list the .png file names, ignoring __MACOSX entries.

    Returns (error, names); error is None if the CRC test passes.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            bad_member = archive.testzip()
            members = [PurePosixPath(info.filename) for info in archive.infolist() if not info.is_dir()]
    except zipfile.BadZipFile as error:
        return f"not a valid zip file: {error}", []
    names = [m.name for m in members if "__MACOSX" not in m.parts and m.suffix.lower() == ".png"]
    return (None if bad_member is None else f"CRC error in {bad_member}"), names


def print_names(title: str, names: list[str]) -> None:
    print(f"{title}: {len(names)}")
    for name in names[:NAMES_SHOWN]:
        print(f"  {name}")
    if len(names) > NAMES_SHOWN:
        print(f"  ... and {len(names) - NAMES_SHOWN} more")


def verify_manual_download(source: str, page_url: str, metadata_file: str, image_zips: list[str]) -> bool:
    source_dir = RAW_DIR / source
    paths = [source_dir / name for name in [metadata_file, *image_zips]]
    missing_files = [path for path in paths if not path.is_file()]
    if missing_files:
        names = ", ".join(path.relative_to(REPO_ROOT).as_posix() for path in missing_files)
        sys.exit(f"Missing {names}. Download {source} manually from {page_url}")

    for path in paths:
        print(f"{path.relative_to(source_dir).as_posix()}: computing MD5", flush=True)
        update_manifest(manifest_row(source, path, md5sum(path), None))

    crc_errors: dict[str, str | None] = {}
    png_counts: Counter = Counter()
    for zip_name in image_zips:
        print(f"{zip_name}: running CRC test", flush=True)
        crc_errors[zip_name], names = inspect_zip(source_dir / zip_name)
        png_counts.update(names)

    with (source_dir / metadata_file).open(newline="", encoding="utf-8") as f:
        img_ids = [row["img_id"] for row in csv.DictReader(f)]
    expected = {img_id if img_id.lower().endswith(".png") else f"{img_id}.png" for img_id in img_ids}
    missing = sorted(expected - png_counts.keys())
    extra = sorted(png_counts.keys() - expected)
    duplicated = sorted(name for name, count in png_counts.items() if count > 1)

    print(f"\nFiles found:        {len(paths)} / {len(paths)}")
    print("CRC test:")
    for zip_name, error in crc_errors.items():
        print(f"  {zip_name}: {error or 'ok'}")
    print(f"Metadata rows:      {len(img_ids)}")
    print(f"PNG files in zips:  {png_counts.total()}")
    print_names("Missing", missing)
    print_names("Extra", extra)
    print_names("In more than one place", duplicated)

    crc_ok = all(error is None for error in crc_errors.values())
    return crc_ok and not (missing or extra or duplicated)


SOURCES: dict[str, Callable[[str], bool]] = {
    "ham10000": partial(download_files, files=HAM10000_FILES),
    "bcn20000": partial(download_isic_collection, collection_id=249),
    "pad_ufes_20": partial(
        verify_manual_download,
        page_url=PAD_UFES_20_PAGE,
        metadata_file="metadata.csv",
        image_zips=["images/imgs_part_1.zip", "images/imgs_part_2.zip", "images/imgs_part_3.zip"],
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=sorted(SOURCES))
    args = parser.parse_args()
    return 0 if SOURCES[args.source](args.source) else 1


if __name__ == "__main__":
    sys.exit(main())
