"""Build one unified metadata table from the raw sources and save it to data/clean/metadata.parquet."""

import json
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_PATH = REPO_ROOT / "data" / "clean" / "metadata.parquet"
LABEL_MAPPING_PATH = REPO_ROOT / "results" / "A2_label_mapping.csv"
DUPLICATES_PATH = REPO_ROOT / "results" / "A1_exact_duplicates.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EXAMPLES_SHOWN = 10

COLUMNS = [
    "image_id",
    "source",
    "sub_source",
    "image_type",
    "patient_id",
    "lesion_id",
    "group_id",
    "diagnosis_original",
    "diagnosis",
    "benign_malignant",
    "age",
    "sex",
    "site_original",
    "site",
    "skin_type",
    "confirmation",
    "raw_path",
    "exclude_reason",
]
STRING_COLUMNS = [column for column in COLUMNS if column not in {"age", "skin_type"}]

EXPECTED_ROWS = {"ham10000": 10015, "bcn20000": 18946, "pad_ufes_20": 2298}
EXPECTED_EXCLUSIONS = {"no_diagnosis": 1156, "conflicting_labels": 24, "duplicate": 5, "used": 30074}
IMAGE_DIRS = {
    "ham10000": RAW_DIR / "ham10000" / "extracted",
    "bcn20000": RAW_DIR / "bcn20000" / "images",
    "pad_ufes_20": RAW_DIR / "pad_ufes_20" / "extracted",
}

DIAGNOSIS = {
    "ham10000": {
        "nv": "nevus",
        "bkl": "benign_keratosis",
        "df": "dermatofibroma",
        "vasc": "vascular",
        "mel": "melanoma",
        "bcc": "bcc",
        "akiec": "actinic_keratosis",
    },
    "bcn20000": {
        "Nevus": "nevus",
        "Seborrheic keratosis": "benign_keratosis",
        "Solar lentigo": "benign_keratosis",
        "Dermatofibroma": "dermatofibroma",
        "Benign soft tissue proliferations - Vascular": "vascular",
        "Scar": "scar",
        "Melanoma, NOS": "melanoma",
        "Melanoma metastasis": "melanoma_metastasis",
        "Basal cell carcinoma": "bcc",
        "Squamous cell carcinoma, NOS": "scc",
        "Solar or actinic keratosis": "actinic_keratosis",
    },
    "pad_ufes_20": {
        "NEV": "nevus",
        "SEK": "benign_keratosis",
        "MEL": "melanoma",
        "BCC": "bcc",
        "SCC": "scc",
        "ACK": "actinic_keratosis",
    },
}
BENIGN_MALIGNANT = {
    "nevus": "benign",
    "benign_keratosis": "benign",
    "dermatofibroma": "benign",
    "vascular": "benign",
    "scar": "benign",
    "melanoma": "malignant",
    "melanoma_metastasis": "malignant",
    "bcc": "malignant",
    "scc": "malignant",
    "actinic_keratosis": None,
}
BCN_DIAGNOSIS_1 = {"Benign": "benign", "Malignant": "malignant", "Indeterminate": None}

SITE = {
    "ham10000": {
        "face": "head_neck",
        "neck": "head_neck",
        "scalp": "head_neck",
        "ear": "head_neck",
        "back": "trunk",
        "trunk": "trunk",
        "abdomen": "trunk",
        "chest": "trunk",
        "upper extremity": "upper_extremity",
        "hand": "upper_extremity",
        "lower extremity": "lower_extremity",
        "foot": "lower_extremity",
        "acral": "palms_soles",
        "genital": "oral_genital",
        "unknown": None,
    },
    "bcn20000": {
        "Head and neck": "head_neck",
        "Trunk": "trunk",
        "Upper extremity": "upper_extremity",
        "Lower extremity": "lower_extremity",
        "acral palms or soles": "palms_soles",
        "oral or genital": "oral_genital",
    },
    "pad_ufes_20": {
        "FACE": "head_neck",
        "NOSE": "head_neck",
        "NECK": "head_neck",
        "EAR": "head_neck",
        "LIP": "head_neck",
        "SCALP": "head_neck",
        "CHEST": "trunk",
        "BACK": "trunk",
        "ABDOMEN": "trunk",
        "FOREARM": "upper_extremity",
        "ARM": "upper_extremity",
        "HAND": "upper_extremity",
        "THIGH": "lower_extremity",
        "FOOT": "lower_extremity",
    },
}

CONFIRMATION = {
    "ham10000": {
        "histo": "histopathology",
        "confocal": "confocal",
        "follow_up": "follow_up",
        "consensus": "clinical_consensus",
    },
    "bcn20000": {
        "histopathology": "histopathology",
        "confocal microscopy with consensus dermoscopy": "confocal",
    },
    "pad_ufes_20": {True: "histopathology", False: "clinical_consensus"},
}

SEX = {"male": "male", "female": "female", "unknown": None}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def examples(values: Iterable) -> str:
    names = sorted(map(str, values))
    shown = ", ".join(names[:EXAMPLES_SHOWN])
    return shown if len(names) <= EXAMPLES_SHOWN else f"{shown}, ... ({len(names)} in total)"


def map_values(values: pd.Series, mapping: dict, source: str, column: str) -> pd.Series:
    """Map every non-missing value, raising if a value has no entry in the mapping."""
    unmapped = set(values.dropna()) - mapping.keys()
    require(not unmapped, f"{source}: {column} values without a mapping: {examples(unmapped)}")
    return values.map(mapping)


# Each loader returns the source columns under unified names. confirmation_original and
# diagnosis_1 are only used for mapping and checks and are not part of the output.


def load_ham() -> pd.DataFrame:
    raw = pd.read_csv(RAW_DIR / "ham10000" / "HAM10000_metadata")
    return pd.DataFrame(
        {
            "image_id": raw["image_id"],
            "sub_source": raw["dataset"],
            "image_type": "dermoscopic",
            "patient_id": None,
            "lesion_id": raw["lesion_id"],
            "group_id": raw["lesion_id"],
            "diagnosis_original": raw["dx"],
            "age": raw["age"],
            "sex": raw["sex"],
            "site_original": raw["localization"],
            "skin_type": None,
            "confirmation_original": raw["dx_type"],
        }
    )


def load_bcn() -> pd.DataFrame:
    with (RAW_DIR / "bcn20000" / "metadata.jsonl").open(encoding="utf-8") as f:
        raw = pd.json_normalize([json.loads(line) for line in f])
    clinical = raw.filter(like="metadata.clinical.").rename(columns=lambda c: c.removeprefix("metadata.clinical."))
    return pd.DataFrame(
        {
            "image_id": raw["isic_id"],
            "sub_source": None,
            "image_type": "dermoscopic",
            "patient_id": None,
            "lesion_id": clinical["lesion_id"],
            "group_id": clinical["lesion_id"],
            "diagnosis_original": clinical["diagnosis_3"].combine_first(clinical["diagnosis_2"]),
            "age": clinical["age_approx"],
            "sex": clinical["sex"],
            "site_original": clinical["anatom_site_1"].combine_first(clinical["anatom_site_special"]),
            "skin_type": None,
            "confirmation_original": clinical["diagnosis_confirm_type"],
            "diagnosis_1": clinical["diagnosis_1"],
        }
    )


def load_pad() -> pd.DataFrame:
    raw = pd.read_csv(RAW_DIR / "pad_ufes_20" / "metadata.csv")
    return pd.DataFrame(
        {
            "image_id": raw["img_id"].map(lambda name: Path(name).stem),
            "sub_source": None,
            "image_type": "smartphone",
            "patient_id": raw["patient_id"],
            # lesion_id values are reused across patients, so they are qualified by patient.
            "lesion_id": raw["patient_id"] + "_" + raw["lesion_id"].astype(str),
            "group_id": raw["patient_id"],
            "diagnosis_original": raw["diagnostic"],
            "age": raw["age"],
            "sex": raw["gender"],
            "site_original": raw["region"],
            "skin_type": raw["fitspatrick"].astype("Int64"),
            "confirmation_original": raw["biopsed"],
        }
    )


LOADERS: dict[str, Callable[[], pd.DataFrame]] = {
    "ham10000": load_ham,
    "bcn20000": load_bcn,
    "pad_ufes_20": load_pad,
}


def image_paths(source: str, image_ids: pd.Series) -> pd.Series:
    """Return the repo-relative image path for each id, raising unless each id has exactly one file."""
    folder = IMAGE_DIRS[source]
    require(folder.is_dir(), f"{source}: image folder {folder.relative_to(REPO_ROOT).as_posix()} does not exist")

    paths_by_stem: dict[str, list[Path]] = {}
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            paths_by_stem.setdefault(path.stem, []).append(path)

    bad = [image_id for image_id in image_ids if len(paths_by_stem.get(image_id, [])) != 1]
    require(not bad, f"{source}: {len(bad)} rows do not have exactly one image file: {examples(bad)}")
    return image_ids.map(lambda image_id: paths_by_stem[image_id][0].relative_to(REPO_ROOT).as_posix())


def harmonize(source: str, table: pd.DataFrame) -> pd.DataFrame:
    expected_rows = EXPECTED_ROWS[source]
    require(len(table) == expected_rows, f"{source}: expected {expected_rows} rows, found {len(table)}")

    age = pd.to_numeric(table["age"])
    diagnosis = map_values(table["diagnosis_original"], DIAGNOSIS[source], source, "diagnosis_original")
    return table.assign(
        source=source,
        diagnosis=diagnosis,
        benign_malignant=diagnosis.map(BENIGN_MALIGNANT),
        age=age.mask(age == 0),
        sex=map_values(table["sex"].str.lower(), SEX, source, "sex"),
        site=map_values(table["site_original"], SITE[source], source, "site_original"),
        confirmation=map_values(table["confirmation_original"], CONFIRMATION[source], source, "confirmation"),
        raw_path=image_paths(source, table["image_id"]),
    )


def check_bcn_benign_malignant(table: pd.DataFrame) -> None:
    expected = map_values(table["diagnosis_1"], BCN_DIAGNOSIS_1, "bcn20000", "diagnosis_1")
    actual = table["benign_malignant"]
    agrees = (expected == actual) | (expected.isna() & actual.isna())
    require(
        agrees.all(),
        f"bcn20000: benign_malignant disagrees with diagnosis_1 for {(~agrees).sum()} images: "
        f"{examples(table.loc[~agrees, 'image_id'])}",
    )


def check_unique_image_ids(table: pd.DataFrame) -> None:
    duplicated = table.loc[table["image_id"].duplicated(keep=False), "image_id"].unique()
    require(len(duplicated) == 0, f"image_id values that occur more than once: {examples(duplicated)}")


def check_lesions(table: pd.DataFrame) -> None:
    lesions = table.dropna(subset=["lesion_id"]).groupby("lesion_id")
    diagnoses = lesions["diagnosis"].nunique()
    groups = lesions["group_id"].nunique(dropna=False)
    require(
        (diagnoses <= 1).all(),
        f"lesion_id values with more than one diagnosis: {examples(diagnoses.index[diagnoses > 1])}",
    )
    require(
        (groups == 1).all(),
        f"lesion_id values without exactly one group_id: {examples(groups.index[groups != 1])}",
    )


def kept_copy(copies: pd.DataFrame) -> str:
    """Return the image_id to keep: histopathology confirmed first, then the first image_id."""
    return copies.assign(rank=copies["confirmation"].ne("histopathology")).sort_values(["rank", "image_id"])["image_id"].iloc[0]


def duplicate_reasons(table: pd.DataFrame) -> dict[str, str]:
    """Return the exclude reason of every exact duplicate copy that is not kept, keyed by image_id."""
    copies = pd.read_csv(DUPLICATES_PATH)
    copies["image_id"] = copies["file"].map(lambda name: Path(name).stem)
    unknown = set(copies["image_id"]) - set(table["image_id"])
    require(
        not unknown,
        f"{DUPLICATES_PATH.relative_to(REPO_ROOT).as_posix()}: files without a row in the table: {examples(unknown)}",
    )
    copies = copies.merge(table[["image_id", "diagnosis", "confirmation"]], on="image_id")

    reasons: dict[str, str] = {}
    for _, group in copies.groupby("md5"):
        if group["diagnosis"].nunique(dropna=False) > 1:
            reasons.update(dict.fromkeys(group["image_id"], "conflicting_labels"))
        else:
            kept = kept_copy(group)
            reasons.update(dict.fromkeys(group.loc[group["image_id"] != kept, "image_id"], "duplicate"))
    return reasons


def exclude_reasons(table: pd.DataFrame) -> pd.Series:
    # A missing diagnosis takes precedence over a duplicate reason.
    no_diagnosis = pd.Series("no_diagnosis", index=table.index).where(table["diagnosis"].isna())
    return no_diagnosis.fillna(table["image_id"].map(duplicate_reasons(table)))


def check_exclusions(table: pd.DataFrame) -> None:
    totals = table["exclude_reason"].fillna("used").value_counts().to_dict()
    require(totals == EXPECTED_EXCLUSIONS, f"exclude_reason totals {totals}, expected {EXPECTED_EXCLUSIONS}")


def build_table() -> pd.DataFrame:
    parts = []
    for source, load in LOADERS.items():
        part = harmonize(source, load())
        if source == "bcn20000":
            check_bcn_benign_malignant(part)
        parts.append(part)

    table = pd.concat(parts, ignore_index=True)
    check_unique_image_ids(table)
    check_lesions(table)
    table = table.assign(exclude_reason=exclude_reasons(table))
    check_exclusions(table)
    return table[COLUMNS].astype({column: "string" for column in STRING_COLUMNS})


def label_mapping(table: pd.DataFrame) -> pd.DataFrame:
    return (
        table.groupby(["source", "diagnosis_original", "diagnosis", "benign_malignant"], dropna=False)
        .agg(images=("image_id", "size"), lesions=("lesion_id", "nunique"))
        .reset_index()
    )


def counts_by_source(table: pd.DataFrame, column: str, missing_label: str = "missing") -> pd.DataFrame:
    return pd.crosstab(table[column].astype(object).fillna(missing_label), table["source"])


def print_section(title: str, frame: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(frame.to_string())


def print_summary(table: pd.DataFrame) -> None:
    by_source = table.groupby("source")
    print_section("Rows and lesions", by_source.agg(rows=("image_id", "size"), lesions=("lesion_id", "nunique")))
    for column in ["benign_malignant", "diagnosis", "site", "confirmation"]:
        print_section(f"{column} per source", counts_by_source(table, column))
    print_section("Missing values", table.drop(columns="source").isna().groupby(table["source"]).sum().T)
    print_section("exclude_reason per source", counts_by_source(table, "exclude_reason", missing_label="used"))
    used = table[table["exclude_reason"].isna()]
    print_section("benign_malignant per source, used images", counts_by_source(used, "benign_malignant"))


def main() -> None:
    table = build_table()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT_PATH, index=False)
    label_mapping(table).to_csv(LABEL_MAPPING_PATH, index=False)

    print_summary(table)
    print(f"\nWrote {OUTPUT_PATH.relative_to(REPO_ROOT).as_posix()}")
    print(f"Wrote {LABEL_MAPPING_PATH.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
