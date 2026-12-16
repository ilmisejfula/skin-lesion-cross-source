"""Exclude lesions stored under several group IDs, linked by verified near-duplicate pairs.

Runs after make_splits.py and changes only exclude_reason in data/clean/metadata.parquet.
"""

import argparse
import json
from collections.abc import Iterable

import pandas as pd

from build_metadata import OUTPUT_PATH as METADATA_PATH
from build_metadata import REPO_ROOT
from make_splits import SPLITS

VERIFIED_PATH = REPO_ROOT / "data" / "vectors" / "near_duplicate_verified.csv"
REJECTED_PATH = REPO_ROOT / "configs" / "rejected_duplicate_pairs.json"
LESIONS_PATH = REPO_ROOT / "results" / "A3_duplicate_lesions.csv"
SPLIT_COUNTS_PATH = REPO_ROOT / "results" / "A3_splits.csv"

MIN_DISTINCT_INLIERS = 10
SOURCES = ["ham10000", "bcn20000", "pad_ufes_20"]
LABELS = ["benign", "malignant", "actinic_keratosis"]
LESION_COLUMNS = ["component", "source", "group_id", "split", "diagnosis", "images", "action"]


def load_rejected() -> set[frozenset[str]]:
    entries = json.loads(REJECTED_PATH.read_text(encoding="utf-8"))
    return {frozenset(entry["group_ids"]) for entry in entries}


def linking_pairs(group_of: pd.Series) -> pd.DataFrame:
    """Return verified pairs of used images with enough distinct inliers that were not rejected."""
    pairs = pd.read_csv(VERIFIED_PATH)
    pairs = pairs[
        (pairs["distinct_inliers"] >= MIN_DISTINCT_INLIERS)
        & pairs["image_id_a"].isin(group_of.index)
        & pairs["image_id_b"].isin(group_of.index)
    ]
    rejected = load_rejected()
    group_ids = zip(pairs["image_id_a"].map(group_of), pairs["image_id_b"].map(group_of))
    accepted = [frozenset(ids) not in rejected for ids in group_ids]
    return pairs[accepted]


def connected_components(edges: Iterable[tuple[str, str]]) -> dict[str, int]:
    """Number the connected components of the edges from 1, in the order of their smallest node."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in edges:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)
    roots = {node: find(node) for node in parent}
    numbers = {root: number for number, root in enumerate(sorted(set(roots.values())), 1)}
    return {node: numbers[root] for node, root in roots.items()}


def decide(images: pd.DataFrame) -> tuple[str, pd.Series]:
    """Return the rule applied to a component and the new exclude_reason of each image (missing when kept)."""
    if images["diagnosis"].nunique() > 1:
        return "conflicting_labels", pd.Series("conflicting_labels", index=images.index, dtype="string")
    present = [split for split in SPLITS if split in set(images["split"])]
    if len(present) > 1:
        return "duplicate", pd.Series("duplicate", index=images.index, dtype="string").where(
            images["split"] != present[0]
        )
    return "unchanged", pd.Series(pd.NA, index=images.index, dtype="string")


def exclusions(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[int, str]]:
    """Return the component members, their new exclude reasons and the rule per component."""
    used = table[table["exclude_reason"].isna()]
    group_key = used["source"] + "/" + used["group_id"]
    pairs = linking_pairs(pd.Series(used["group_id"].to_numpy(), index=used["image_id"]))
    key_of = pd.Series(group_key.to_numpy(), index=used["image_id"])
    component_of = connected_components(zip(key_of[pairs["image_id_a"]], key_of[pairs["image_id_b"]]))

    members = used.assign(component=group_key.map(component_of)).dropna(subset=["component"])
    members["component"] = members["component"].astype(int)
    reasons = pd.Series(pd.NA, index=members.index, dtype="string")
    rules = {}
    for component, images in members.groupby("component"):
        rules[component], reasons.loc[images.index] = decide(images)
    return members, reasons, rules


def lesion_table(members: pd.DataFrame, reasons: pd.Series) -> pd.DataFrame:
    return (
        members.assign(action=reasons.fillna("keep"))
        .groupby(["component", "source", "group_id", "split", "diagnosis", "action"])
        .size()
        .rename("images")
        .reset_index()[LESION_COLUMNS]
    )


def used_counts(exclude_reason: pd.Series, table: pd.DataFrame) -> pd.DataFrame:
    used = table[exclude_reason.isna()]
    return pd.crosstab(used["source"], used["split"]).reindex(index=SOURCES, columns=SPLITS, fill_value=0)


def split_counts(table: pd.DataFrame) -> pd.DataFrame:
    used = table[table["exclude_reason"].isna()]
    label = used["benign_malignant"].mask(used["diagnosis"] == "actinic_keratosis", "actinic_keratosis")
    counts = pd.crosstab([used["source"], used["split"]], label).reindex(
        index=pd.MultiIndex.from_product([SOURCES, SPLITS], names=["source", "split"]), columns=LABELS, fill_value=0
    )
    counts.insert(0, "images", counts.sum(axis=1))
    return counts.reset_index()


def print_section(title: str, frame: pd.DataFrame | pd.Series) -> None:
    print(f"\n{title}")
    print(frame.to_string())


def print_summary(table: pd.DataFrame, updated: pd.Series, lesions: pd.DataFrame, rules: dict[int, str]) -> None:
    print(f"Components: {len(rules)}")
    print_section("Components per rule", pd.Series(rules).value_counts().rename("components"))

    newly_excluded = updated.notna() & table["exclude_reason"].isna()
    excluded = table[newly_excluded]
    print_section(
        "Excluded images", excluded.groupby(["source", "split", updated[newly_excluded]]).size().rename("images")
    )

    conflicts = [component for component, rule in rules.items() if rule == "conflicting_labels"]
    print(f"\nConflict components: {len(conflicts)}")
    for component in conflicts:
        rows = lesions[lesions["component"] == component]
        print(rows[["source", "group_id", "split", "diagnosis", "images"]].to_string(index=False))
        print()

    before = used_counts(table["exclude_reason"], table)
    after = used_counts(updated, table)
    print_section("Used images per source and split", pd.concat({"before": before, "after": after}, axis=1))


def write_metadata(table: pd.DataFrame) -> None:
    part = METADATA_PATH.with_name(METADATA_PATH.name + ".part")
    table.to_parquet(part, index=False)
    part.replace(METADATA_PATH)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print the result and write nothing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table = pd.read_parquet(METADATA_PATH)
    members, reasons, rules = exclusions(table)

    updated = table["exclude_reason"].copy()
    excluded = reasons.dropna()
    updated.loc[excluded.index] = excluded

    lesions = lesion_table(members, reasons)
    print_summary(table, updated, lesions, rules)
    if args.dry_run:
        print("\nDry run: nothing written")
        return

    table = table.assign(exclude_reason=updated)
    write_metadata(table)
    lesions.to_csv(LESIONS_PATH, index=False)
    split_counts(table).to_csv(SPLIT_COUNTS_PATH, index=False)
    for path in [METADATA_PATH, LESIONS_PATH, SPLIT_COUNTS_PATH]:
        print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
