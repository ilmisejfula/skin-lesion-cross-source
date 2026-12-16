"""Assign train, val and test splits per source to the used images in data/clean/metadata.parquet."""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import REPO_ROOT, examples, require

SPLITS_PATH = REPO_ROOT / "results" / "A2_splits.csv"
N_SPLITS = 5
RANDOM_STATE = 0
FOLD_SPLITS = {0: "test", 1: "val", 2: "train", 3: "train", 4: "train"}
SPLITS = ["train", "val", "test"]


def split_source(used: pd.DataFrame) -> pd.Series:
    """Assign one split per used image of a source, grouped by group_id and stratified by diagnosis."""
    used = used.sort_values("image_id")
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    split = pd.Series(pd.NA, index=used.index, dtype="string")
    folds = splitter.split(used, used["diagnosis"].to_numpy(), used["group_id"].to_numpy())
    for fold, (_, fold_positions) in enumerate(folds):
        split.iloc[fold_positions] = FOLD_SPLITS[fold]
    return split


def assign_splits(table: pd.DataFrame) -> pd.Series:
    used = table[table["exclude_reason"].isna()]
    no_group = used.loc[used["group_id"].isna(), "image_id"]
    require(no_group.empty, f"{len(no_group)} used images have no group_id: {examples(no_group)}")

    split = pd.Series(pd.NA, index=table.index, dtype="string")
    for _, part in used.groupby("source"):
        source_split = split_source(part)
        split.loc[source_split.index] = source_split
    return split


def check_splits(table: pd.DataFrame) -> None:
    used = table["exclude_reason"].isna()
    require(
        (table["split"].notna() == used).all(),
        "every used image must have a split and no excluded image may have one",
    )

    assigned = table[used]
    splits_per_group = assigned.groupby(["source", "group_id"])["split"].nunique()
    leaking = splits_per_group.index[splits_per_group > 1].get_level_values("group_id")
    require(leaking.empty, f"group_id values in more than one split: {examples(leaking)}")

    for source, part in assigned.groupby("source"):
        counts = pd.crosstab(part["diagnosis"], part["split"]).reindex(columns=SPLITS, fill_value=0)
        absent = [f"{diagnosis} in {split}" for (diagnosis, split), n in counts.stack().items() if n == 0]
        require(not absent, f"{source}: diagnoses missing from a split: {examples(absent)}")


def split_counts(used: pd.DataFrame) -> pd.DataFrame:
    return (
        used.groupby(["source", "split", "diagnosis", "benign_malignant"], dropna=False)
        .agg(images=("image_id", "size"), lesions=("lesion_id", "nunique"), groups=("group_id", "nunique"))
        .reset_index()
    )


def split_overview(used: pd.DataFrame) -> pd.DataFrame:
    overview = used.groupby(["source", "split"]).agg(
        images=("image_id", "size"),
        lesions=("lesion_id", "nunique"),
        groups=("group_id", "nunique"),
        benign=("benign_malignant", lambda s: s.eq("benign").sum()),
        malignant=("benign_malignant", lambda s: s.eq("malignant").sum()),
        actinic_keratosis=("diagnosis", lambda s: s.eq("actinic_keratosis").sum()),
    )
    overview["image_share"] = overview["images"] / overview.groupby(level="source")["images"].transform("sum")
    overview["malignant_share"] = overview["malignant"] / overview["images"]
    columns = ["images", "image_share", "lesions", "groups", "benign", "malignant", "malignant_share", "actinic_keratosis"]
    return overview[columns].reindex(SPLITS, level="split").round(3)


def print_section(title: str, frame: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(frame.to_string())


def print_summary(table: pd.DataFrame) -> None:
    used = table[table["split"].notna()]
    print_section("Splits per source", split_overview(used))
    print_section(
        "diagnosis per source and split",
        pd.crosstab([used["source"], used["diagnosis"]], used["split"])[SPLITS],
    )
    pad = used[used["source"] == "pad_ufes_20"]
    print_section(
        "pad_ufes_20 skin_type per split",
        pd.crosstab(pad["skin_type"].astype(object).fillna("missing"), pad["split"])[SPLITS],
    )


def main() -> None:
    table = pd.read_parquet(METADATA_PATH)
    table = table.assign(split=assign_splits(table))
    check_splits(table)

    table.to_parquet(METADATA_PATH, index=False)
    split_counts(table[table["split"].notna()]).to_csv(SPLITS_PATH, index=False)

    print_summary(table)
    print(f"\nWrote {METADATA_PATH.relative_to(REPO_ROOT).as_posix()}")
    print(f"Wrote {SPLITS_PATH.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
