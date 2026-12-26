
import numpy as np
import pandas as pd

from sections.supervised.config import (
    INTENT_CLASSES,
    INTENT_COLUMNS,
    OUTPUT_DATA_DIR,
    OUTPUT_SPLITS_DIR,
)


PREPARED_DATA_PATH = OUTPUT_DATA_DIR / "prepared_data.parquet"
ANALYSIS_DIR = OUTPUT_SPLITS_DIR / "analysis"

SPLIT_NAMES = [
    "random_multilabel",
    "chronological",
    *(f"template_small_fold_{i}" for i in range(1, 6)),
    *(f"template_holdout_group_{i}" for i in range(3)),
]


# ==================================================
# 1. Load and validate data
# ==================================================

def load_prepared_data() -> pd.DataFrame:
    if not PREPARED_DATA_PATH.exists():
        raise FileNotFoundError(PREPARED_DATA_PATH)

    df = pd.read_parquet(PREPARED_DATA_PATH)

    required = [
        "session_id",
        "first_timestamp",
        "normalized_session",
        "template_id",
        "group_id",
        *INTENT_COLUMNS,
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df["session_id"].duplicated().any():
        raise ValueError("session_id must be unique.")

    df = df.copy()
    df["first_timestamp"] = pd.to_datetime(
        df["first_timestamp"],
        utc=True,
    )
    df["normalized_session"] = (
        df["normalized_session"].fillna("").astype(str)
    )

    return df


# ==================================================
# 2. Load a saved split manifest
# ==================================================

def load_split(
    df: pd.DataFrame,
    split_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    path = OUTPUT_SPLITS_DIR / f"{split_name}.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Missing split manifest: {path}"
        )

    manifest = pd.read_csv(path)

    required = [
        "row_index",
        "session_id",
        "group_id",
        "partition",
    ]

    missing = [c for c in required if c not in manifest.columns]

    if missing:
        raise ValueError(
            f"{split_name}: missing manifest columns {missing}"
        )

    if manifest["row_index"].duplicated().any():
        raise ValueError(
            f"{split_name}: duplicate row_index values."
        )

    if len(manifest) != len(df):
        raise ValueError(
            f"{split_name}: manifest has {len(manifest)} rows, "
            f"but dataset has {len(df)}."
        )

    expected_indices = np.arange(len(df))

    if not np.array_equal(
        np.sort(manifest["row_index"].to_numpy()),
        expected_indices,
    ):
        raise ValueError(
            f"{split_name}: manifest does not cover all row indices."
        )

    # Restore the original dataset row order.
    manifest = manifest.sort_values("row_index").reset_index(drop=True)

    if not np.array_equal(
        manifest["session_id"].to_numpy(),
        df["session_id"].to_numpy(),
    ):
        raise ValueError(
            f"{split_name}: session IDs do not match prepared_data.parquet."
        )

    if not np.array_equal(
        manifest["group_id"].to_numpy(),
        df["group_id"].to_numpy(),
    ):
        raise ValueError(
            f"{split_name}: group IDs do not match prepared data."
        )

    if not set(manifest["partition"].unique()).issubset(
        {"train", "validation"}
    ):
        raise ValueError(
            f"{split_name}: unexpected partition values."
        )

    train_indices = manifest.loc[
        manifest["partition"] == "train", "row_index"
    ].to_numpy(dtype=int)

    validation_indices = manifest.loc[
        manifest["partition"] == "validation", "row_index"
    ].to_numpy(dtype=int)

    if len(train_indices) == 0 or len(validation_indices) == 0:
        raise ValueError(
            f"{split_name}: one partition is empty."
        )

    train = df.iloc[train_indices].copy()
    validation = df.iloc[validation_indices].copy()

    return train, validation


# ==================================================
# 3. Per-label support
# ==================================================

def analyze_label_support(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    split_name: str,
) -> list[dict]:

    results = []

    for label, column in zip(INTENT_CLASSES, INTENT_COLUMNS):

        train_positive = int(train[column].sum())
        validation_positive = int(validation[column].sum())

        train_negative = len(train) - train_positive
        validation_negative = len(validation) - validation_positive

        results.append({
            "split_name": split_name,
            "intent": label,
            "train_positive": train_positive,
            "train_negative": train_negative,
            "train_prevalence_pct": (
                train_positive / len(train) * 100
            ),
            "validation_positive": validation_positive,
            "validation_negative": validation_negative,
            "validation_prevalence_pct": (
                validation_positive / len(validation) * 100
            ),
            "validation_has_positive": validation_positive > 0,
            "validation_has_negative": validation_negative > 0,
        })

    return results


# ==================================================
# 4. Exact normalized-text overlap
# ==================================================

def analyze_text_overlap(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> dict:

    train_texts = train["normalized_session"]
    validation_texts = validation["normalized_session"]

    train_unique = set(train_texts)
    validation_unique = set(validation_texts)

    shared_unique = train_unique.intersection(validation_unique)

    # Count validation rows whose normalized text appears at
    # least once in training. This is more informative than
    # comparing only the number of unique strings.
    validation_seen_mask = validation_texts.isin(train_unique)

    seen_validation_rows = int(validation_seen_mask.sum())

    # Empty normalized strings should not count as meaningful
    # textual overlap.
    nonempty_validation = validation_texts.str.strip().ne("")
    nonempty_train_texts = set(
        train_texts[train_texts.str.strip().ne("")]
    )

    nonempty_seen_mask = (
        validation_texts.isin(nonempty_train_texts)
        & nonempty_validation
    )

    nonempty_validation_count = int(nonempty_validation.sum())
    nonempty_seen_rows = int(nonempty_seen_mask.sum())

    return {
        "train_unique_normalized_texts": len(train_unique),
        "validation_unique_normalized_texts": len(validation_unique),
        "shared_unique_normalized_texts": len(shared_unique),
        "shared_unique_text_pct_of_validation": (
            len(shared_unique) / len(validation_unique) * 100
            if validation_unique else 0
        ),
        "validation_rows_seen_in_train": seen_validation_rows,
        "validation_rows_seen_in_train_pct": (
            seen_validation_rows / len(validation) * 100
        ),
        "nonempty_validation_rows": nonempty_validation_count,
        "nonempty_validation_rows_seen_in_train": nonempty_seen_rows,
        "nonempty_validation_seen_in_train_pct": (
            nonempty_seen_rows / nonempty_validation_count * 100
            if nonempty_validation_count else 0
        ),
    }


# ==================================================
# 5. Template-group overlap
# ==================================================

def analyze_group_overlap(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> dict:

    train_groups = set(train["group_id"])
    validation_groups = set(validation["group_id"])

    shared_groups = train_groups.intersection(validation_groups)

    return {
        "train_unique_groups": len(train_groups),
        "validation_unique_groups": len(validation_groups),
        "shared_groups": len(shared_groups),
        "shared_groups_pct_of_validation": (
            len(shared_groups) / len(validation_groups) * 100
            if validation_groups else 0
        ),
        "group_disjoint": len(shared_groups) == 0,
    }


# ==================================================
# 6. Timestamp coverage
# ==================================================

def analyze_time_coverage(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> dict:

    train_min = train["first_timestamp"].min()
    train_max = train["first_timestamp"].max()

    validation_min = validation["first_timestamp"].min()
    validation_max = validation["first_timestamp"].max()

    return {
        "train_start": train_min,
        "train_end": train_max,
        "validation_start": validation_min,
        "validation_end": validation_max,
        "chronological_order": train_max < validation_min,
        "time_ranges_overlap": not (
            train_max < validation_min
            or validation_max < train_min
        ),
    }


# ==================================================
# 7. Group composition
# ==================================================

def analyze_group_distribution(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    split_name: str,
) -> list[dict]:

    results = []

    for partition_name, partition in [
        ("train", train),
        ("validation", validation),
    ]:
        counts = partition["group_id"].value_counts()

        for group_id, count in counts.items():
            results.append({
                "split_name": split_name,
                "partition": partition_name,
                "group_id": group_id,
                "sessions": int(count),
                "partition_percentage": (
                    count / len(partition) * 100
                ),
            })

    return results


# ==================================================
# 8. Analyze all splits
# ==================================================

def main() -> None:

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading prepared dataset...")
    df = load_prepared_data()

    summary_results = []
    label_results = []
    group_results = []

    for split_name in SPLIT_NAMES:

        print(f"\nAnalyzing: {split_name}")

        train, validation = load_split(df, split_name)

        text_overlap = analyze_text_overlap(train, validation)
        group_overlap = analyze_group_overlap(train, validation)
        time_coverage = analyze_time_coverage(train, validation)

        summary = {
            "split_name": split_name,
            "train_sessions": len(train),
            "validation_sessions": len(validation),
            "validation_percentage": (
                len(validation) / len(df) * 100
            ),
            **text_overlap,
            **group_overlap,
            **time_coverage,
        }

        summary_results.append(summary)

        label_results.extend(
            analyze_label_support(
                train,
                validation,
                split_name,
            )
        )

        group_results.extend(
            analyze_group_distribution(
                train,
                validation,
                split_name,
            )
        )

        print(
            f"  Text overlap: "
            f"{text_overlap['nonempty_validation_seen_in_train_pct']:.2f}% "
            f"of nonempty validation sessions"
        )
        print(
            f"  Shared template groups: "
            f"{group_overlap['shared_groups']:,}"
        )
        print(
            f"  Group-disjoint: "
            f"{group_overlap['group_disjoint']}"
        )
        print(
            f"  Chronological order: "
            f"{time_coverage['chronological_order']}"
        )

    summary_df = pd.DataFrame(summary_results)
    labels_df = pd.DataFrame(label_results)
    groups_df = pd.DataFrame(group_results)

    summary_df.to_csv(
        ANALYSIS_DIR / "split_overlap_summary.csv",
        index=False,
    )

    labels_df.to_csv(
        ANALYSIS_DIR / "per_label_support.csv",
        index=False,
    )

    groups_df.to_csv(
        ANALYSIS_DIR / "group_distribution.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("VALIDATION ANALYSIS COMPLETE")
    print("=" * 65)

    print("\nSplit overlap summary:")
    print(
        summary_df[
            [
                "split_name",
                "validation_sessions",
                "nonempty_validation_seen_in_train_pct",
                "shared_groups",
                "group_disjoint",
                "chronological_order",
            ]
        ].to_string(index=False)
    )

    print("\nPer-label support:")
    print(
        labels_df[
            [
                "split_name",
                "intent",
                "train_positive",
                "validation_positive",
                "validation_prevalence_pct",
            ]
        ].to_string(index=False)
    )

    print(f"\nReports saved to: {ANALYSIS_DIR}")


if __name__ == "__main__":
    main()
