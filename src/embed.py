"""Compute embeddings of all used images with a pretrained model and save them per source."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from build_metadata import REPO_ROOT, examples, require
from standardize_images import load_used, output_path

VECTORS_DIR = REPO_ROOT / "data" / "vectors"
TIMING_PATH = REPO_ROOT / "results" / "A3_embedding_time.csv"
PANDERM_DIR = REPO_ROOT / "data" / "models" / "panderm"
PANDERM_CHECKPOINT = PANDERM_DIR / "panderm_bb_data6_checkpoint-499.pth"
DINOV2_NAME = "vit_base_patch14_dinov2.lvd142m"

SOURCES = ["ham10000", "bcn20000", "pad_ufes_20"]
EMBEDDING_DIM = 768
SAMPLE_SEED = 0
DEVICE = torch.device("cuda")
TIMING_COLUMNS = ["model", "source", "images", "seconds", "images_per_second", "file_mb"]

PREPROCESS = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


class ImageDataset(Dataset):
    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return PREPROCESS(image.convert("RGB"))


def load_dinov2() -> torch.nn.Module:
    return timm.create_model(DINOV2_NAME, pretrained=True, num_classes=0, img_size=224)


def load_panderm() -> torch.nn.Module:
    sys.path.insert(0, str(PANDERM_DIR))
    from panderm_vit import panderm_base_patch16_224

    model = panderm_base_patch16_224()
    state = torch.load(PANDERM_CHECKPOINT, map_location="cpu", weights_only=True)
    result = model.load_state_dict(state, strict=False)
    require(
        set(result.missing_keys) == {"head.weight", "head.bias"} and not result.unexpected_keys,
        f"unexpected PanDerm checkpoint: missing keys {examples(result.missing_keys)}; "
        f"unexpected keys {examples(result.unexpected_keys)}",
    )
    model.head = torch.nn.Identity()
    return model


MODELS = {"dinov2": load_dinov2, "panderm": load_panderm}


def embed(model: torch.nn.Module, paths: list[Path], batch_size: int, workers: int) -> tuple[np.ndarray, float]:
    """Return the embeddings in the order of paths and the seconds from the start of loading to the last batch."""
    loader = DataLoader(
        ImageDataset(paths), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True
    )
    batches = []
    start = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            batches.append(model(batch.to(DEVICE, non_blocking=True)).cpu().numpy())
    return np.concatenate(batches), time.perf_counter() - start


def check_embeddings(image_ids: list[str], embeddings: np.ndarray) -> None:
    expected_shape = (len(image_ids), EMBEDDING_DIM)
    require(embeddings.shape == expected_shape, f"embeddings have shape {embeddings.shape}, expected {expected_shape}")
    require(np.isfinite(embeddings).all(), "embeddings contain values that are not finite")
    require(len(set(image_ids)) == len(image_ids), "image_ids are not unique")


def save_vectors(target: Path, image_ids: list[str], embeddings: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    # A file object stops numpy from appending .npz to the temporary name.
    with part.open("wb") as f:
        np.savez(f, image_ids=np.array(image_ids, dtype=str), embeddings=embeddings.astype(np.float32))
    part.replace(target)


def record_time(row: dict[str, object]) -> None:
    """Insert or replace the timing row for (model, source)."""
    rows = pd.read_csv(TIMING_PATH).to_dict("records") if TIMING_PATH.is_file() else []
    rows = [r for r in rows if (r["model"], r["source"]) != (row["model"], row["source"])]
    pd.DataFrame([*rows, row], columns=TIMING_COLUMNS).to_csv(TIMING_PATH, index=False)


def run_full(model: torch.nn.Module, used: pd.DataFrame, args: argparse.Namespace) -> None:
    for source in SOURCES:
        target = VECTORS_DIR / args.model / f"{source}.npz"
        if target.exists():
            print(f"{source}: {target.relative_to(REPO_ROOT).as_posix()} exists, skipping")
            continue

        image_ids = sorted(used.loc[used["source"] == source, "image_id"])
        paths = [output_path(source, image_id) for image_id in image_ids]
        embeddings, seconds = embed(model, paths, args.batch_size, args.workers)
        check_embeddings(image_ids, embeddings)
        save_vectors(target, image_ids, embeddings)

        row = {
            "model": args.model,
            "source": source,
            "images": len(image_ids),
            "seconds": round(seconds, 1),
            "images_per_second": round(len(image_ids) / seconds, 1),
            "file_mb": round(target.stat().st_size / 1e6, 1),
        }
        record_time(row)
        print(f"{source}: {row['images']} images in {row['seconds']} s, wrote {target.relative_to(REPO_ROOT).as_posix()}")


def run_timing(model: torch.nn.Module, used: pd.DataFrame, args: argparse.Namespace) -> None:
    sample = used.sample(n=min(args.limit, len(used)), random_state=SAMPLE_SEED)
    paths = [output_path(row.source, row.image_id) for row in sample.itertuples()]

    torch.cuda.reset_peak_memory_stats(DEVICE)
    embeddings, seconds = embed(model, paths, args.batch_size, args.workers)
    images_per_second = len(paths) / seconds

    print(f"Images:            {len(paths)}")
    print(f"Seconds:           {seconds:.1f}")
    print(f"Images per second: {images_per_second:.1f}")
    print(f"Estimated minutes for all {len(used)} used images: {len(used) / images_per_second / 60:.1f}")
    print(f"Peak GPU memory:   {torch.cuda.max_memory_allocated(DEVICE) / 2**20:.0f} MB")
    print(f"Embedding shape:   {embeddings.shape}")
    print(f"All finite:        {bool(np.isfinite(embeddings).all())}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8, help="number of data loading processes")
    parser.add_argument("--limit", type=int, help="embed a random sample of this many images, for timing only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available; embeddings are computed on the GPU only")

    used = load_used()
    model = MODELS[args.model]().to(device=DEVICE, dtype=torch.float32).eval()
    if args.limit is None:
        run_full(model, used, args)
    else:
        run_timing(model, used, args)


if __name__ == "__main__":
    main()
