
from pathlib import Path

import numpy as np
import pandas as pd

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.model_selection import GroupKFold

from sections.supervised.config import (
    INTENT_COLUMNS,
    OUTPUT_DATA_DIR,
    OUTPUT_SPLITS_DIR,
    SEED,
)


# ==================================================
# Configuration
# ==================================================

RANDOM_VALIDATION_SIZE = 0.20
CHRONOLOGICAL_VALIDATION_SIZE = 0.20

N_SMALL_GROUP_FOLDS = 5

# The three largest groups are kept in training
# during the small-group generalization experiment.
N_DOMINANT_GROUPS = 3

PREPARED_DATA_PATH = OUTPUT_DATA_DIR / "prepared_data.parquet"


# ==================================================
# 1. Load prepared data
# ==================================================

def load_prepared_data() -> pd.DataFrame:
    """Load the dataset produced by data_preparation.py."""

    if not PREPARED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {PREPARED_DATA_PATH}\n"
            "Run data_preparation.py first."
        )

    df = pd.read_parquet(PREPARED_DATA_PATH)

    required_columns = [
        "session_id",
        "first_timestamp",
        "group_id",
        *INTENT_COLUMNS,
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df["session_id"].duplicated().any():
        raise ValueError("session_id must be unique.")

    if df["group_id"].isna().any():
        raise ValueError("Missing template group assignments.")

    if df["first_timestamp"].isna().any():
        raise ValueError(
            "Missing timestamps prevent chronological splitting."
        )

    Y = df[INTENT_COLUMNS]

    if Y.isna().any().any():
        raise ValueError("Missing values in target columns.")

    if not Y.isin([0, 1]).all().all():
        raise ValueError("Target columns must be binary.")

    # Use UTC-aware timestamps consistently.
    df = df.copy()
    df["first_timestamp"] = pd.to_datetime(
        df["first_timestamp"],
        utc=True,
    )

    print(f"Loaded {len(df):,} sessions.")
    print(f"Template groups: {df['group_id'].nunique():,}")

    return df


# ==================================================
# 2. Save a split manifest
# ==================================================

def save_split(
    df: pd.DataFrame,
    name: str,
    train_positions: np.ndarray,
    validation_positions: np.ndarray,
) -> dict:
    """
    Save train/validation assignments for one experiment.

    Positions refer to rows in prepared_data.parquet.
    """

    train_positions = np.asarray(train_positions, dtype=int)
    validation_positions = np.asarray(
        validation_positions,
        dtype=int,
    )

    # Check that the partitions do not overlap.
    if np.intersect1d(
        train_positions,
        validation_positions,
    ).size:
        raise ValueError(f"{name}: train/validation overlap.")

    # Check that every session is assigned exactly once.
    all_positions = np.concatenate([
        train_positions,
        validation_positions,
    ])

    if (
        len(all_positions) != len(df)
        or len(np.unique(all_positions)) != len(df)
        or all_positions.min() != 0
        or all_positions.max() != len(df) - 1
    ):
        raise ValueError(
            f"{name}: split does not partition the full dataset."
        )

    train_mask = np.zeros(len(df), dtype=bool)
    train_mask[train_positions] = True

    manifest = df[
        ["session_id", "first_timestamp", "group_id"]
    ].copy()

    manifest.insert(
        0,
        "row_index",
        np.arange(len(df)),
    )

    manifest["partition"] = np.where(
        train_mask,
        "train",
        "validation",
    )

    manifest_path = OUTPUT_SPLITS_DIR / f"{name}.csv"
    manifest.to_csv(manifest_path, index=False)

    train_df = df.iloc[train_positions]
    validation_df = df.iloc[validation_positions]

    summary = {
        "split_name": name,
        "train_sessions": len(train_positions),
        "validation_sessions": len(validation_positions),
        "validation_percentage": (
            len(validation_positions) / len(df) * 100
        ),
        "train_groups": train_df["group_id"].nunique(),
        "validation_groups": validation_df["group_id"].nunique(),
        "train_first_timestamp": train_df["first_timestamp"].min(),
        "train_last_timestamp": train_df["first_timestamp"].max(),
        "validation_first_timestamp": (
            validation_df["first_timestamp"].min()
        ),
        "validation_last_timestamp": (
            validation_df["first_timestamp"].max()
        ),
        "manifest": str(manifest_path),
    }

    print(f"\n{name}")
    print(f"  Training sessions:   {len(train_positions):,}")
    print(f"  Validation sessions: {len(validation_positions):,}")
    print(
        f"  Validation share:    "
        f"{summary['validation_percentage']:.3f}%"
    )
    print(f"  Training groups:     {summary['train_groups']:,}")
    print(
        f"  Validation groups:   "
        f"{summary['validation_groups']:,}"
    )

    return summary


# ==================================================
# 3. Random multilabel-stratified split
# ==================================================

def create_random_split(df: pd.DataFrame) -> dict:
    """
    Create a random 80/20 split using iterative
    multilabel stratification.

    Labels are used to balance this random split.
    They are not used to construct template groups.
    """

    Y = df[INTENT_COLUMNS].to_numpy(dtype=np.uint8)

    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=RANDOM_VALIDATION_SIZE,
        random_state=SEED,
    )

    train_positions, validation_positions = next(
        splitter.split(np.zeros(len(df)), Y)
    )

    return save_split(
        df,
        "random_multilabel",
        train_positions,
        validation_positions,
    )


# ==================================================
# 4. Chronological split
# ==================================================

def create_chronological_split(df: pd.DataFrame) -> dict:
    """
    Train on earlier sessions and validate on later sessions.

    The cutoff is selected from timestamps only.
    Sessions with the same timestamp remain together.
    """

    sorted_timestamps = df["first_timestamp"].sort_values()

    cutoff_position = int(
        np.ceil(
            (1 - CHRONOLOGICAL_VALIDATION_SIZE) * len(df)
        )
    ) - 1

    cutoff_position = max(
        0,
        min(cutoff_position, len(df) - 1),
    )

    cutoff_timestamp = sorted_timestamps.iloc[
        cutoff_position
    ]

    train_positions = np.flatnonzero(
        (df["first_timestamp"] <= cutoff_timestamp).to_numpy()
    )

    validation_positions = np.flatnonzero(
        (df["first_timestamp"] > cutoff_timestamp).to_numpy()
    )

    if len(train_positions) == 0 or len(validation_positions) == 0:
        raise ValueError(
            "Chronological split produced an empty partition."
        )

    print(f"\nChronological cutoff: {cutoff_timestamp}")

    return save_split(
        df,
        "chronological",
        train_positions,
        validation_positions,
    )


# ==================================================
# 5. Template-group validation: smaller groups
# ==================================================

def create_small_group_splits(df: pd.DataFrame) -> list:
    """
    Five-fold group-disjoint validation over smaller groups.

    The three largest groups always remain in training.
    Validation contains only complete, previously unseen
    smaller groups.

    Group assignment uses group_id only, never intent labels.
    """

    group_sizes = df["group_id"].value_counts()

    dominant_groups = (
        group_sizes.head(N_DOMINANT_GROUPS).index.tolist()
    )

    dominant_mask = df["group_id"].isin(
        dominant_groups
    ).to_numpy()

    dominant_positions = np.flatnonzero(dominant_mask)
    small_positions = np.flatnonzero(~dominant_mask)

    small_df = df.iloc[small_positions]
    small_group_ids = small_df["group_id"].to_numpy()

    n_small_groups = small_df["group_id"].nunique()

    if n_small_groups < N_SMALL_GROUP_FOLDS:
        raise ValueError(
            f"Only {n_small_groups} smaller groups available; "
            f"{N_SMALL_GROUP_FOLDS} folds requested."
        )

    print("\nDominant groups kept in training:")
    for group_id in dominant_groups:
        print(
            f"  Group {group_id}: "
            f"{group_sizes.loc[group_id]:,} sessions"
        )

    print(
        f"Smaller groups: {n_small_groups:,} "
        f"({len(small_positions):,} sessions)"
    )

    splitter = GroupKFold(
        n_splits=N_SMALL_GROUP_FOLDS
    )

    summaries = []

    for fold, (small_train_idx, small_validation_idx) in enumerate(
        splitter.split(
            small_positions,
            groups=small_group_ids,
        ),
        start=1,
    ):
        train_positions = np.concatenate([
            dominant_positions,
            small_positions[small_train_idx],
        ])

        validation_positions = (
            small_positions[small_validation_idx]
        )

        summary = save_split(
            df,
            f"template_small_fold_{fold}",
            train_positions,
            validation_positions,
        )

        summary["fold"] = fold
        summary["dominant_groups_in_training"] = str(
            dominant_groups
        )

        summaries.append(summary)

    return summaries


# ==================================================
# 6. Template-group stress tests: dominant groups
# ==================================================

def create_dominant_group_stress_tests(
    df: pd.DataFrame,
) -> list:
    """
    Hold out each of the three dominant groups separately.

    These are distribution-shift stress tests, not standard
    80/20 validation splits.
    """

    group_sizes = df["group_id"].value_counts()

    dominant_groups = (
        group_sizes.head(N_DOMINANT_GROUPS).index.tolist()
    )

    summaries = []

    for group_id in dominant_groups:

        validation_mask = (
            df["group_id"] == group_id
        ).to_numpy()

        validation_positions = np.flatnonzero(
            validation_mask
        )

        train_positions = np.flatnonzero(
            ~validation_mask
        )

        summary = save_split(
            df,
            f"template_holdout_group_{group_id}",
            train_positions,
            validation_positions,
        )

        summary["held_out_group"] = group_id
        summaries.append(summary)

    return summaries


# ==================================================
# 7. Main pipeline
# ==================================================

def main() -> None:

    print("=" * 60)
    print("SECTION 2 - STEP 3: VALIDATION SPLITS")
    print("=" * 60)

    df = load_prepared_data()

    summaries = []

    print("\n[1/4] Random multilabel split")
    summaries.append(
        create_random_split(df)
    )

    print("\n[2/4] Chronological split")
    summaries.append(
        create_chronological_split(df)
    )

    print("\n[3/4] Smaller template-group folds")
    summaries.extend(
        create_small_group_splits(df)
    )

    print("\n[4/4] Dominant-group stress tests")
    summaries.extend(
        create_dominant_group_stress_tests(df)
    )

    summary_df = pd.DataFrame(summaries)

    summary_path = (
        OUTPUT_SPLITS_DIR / "split_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 60)
    print("SPLIT GENERATION COMPLETE")
    print("=" * 60)

    print(f"\nSummary saved to: {summary_path}")
    print(f"Split manifests saved to: {OUTPUT_SPLITS_DIR}")

    print("\nSplit overview:")
    print(
        summary_df[
            [
                "split_name",
                "train_sessions",
                "validation_sessions",
                "validation_percentage",
                "train_groups",
                "validation_groups",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
