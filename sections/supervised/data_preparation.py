
import warnings

import numpy as np
import pandas as pd

from src.data_loader import load_ssh_dataset
from src.sec1.representations import normalize_session

from sections.supervised.config import (
    RAW_DATA_PATH,
    TEMPLATE_GROUPS_PATH,
    INTENT_CLASSES,
    INTENT_COLUMNS,
    OUTPUT_DATA_DIR,
)


# ==================================================
# 1. Load and validate dataset
# ==================================================

def load_and_validate_data() -> pd.DataFrame:
    """Load the original dataset and validate its structure."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = load_ssh_dataset(add_binary_intents=True)

    required_columns = [
        "session_id",
        "full_session",
        "first_timestamp",
        "intents_list",
        *INTENT_COLUMNS,
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required dataset columns: {missing}"
        )

    if df["session_id"].duplicated().any():
        raise ValueError(
            "session_id is not unique. "
            "Cannot safely join template groups."
        )

    # Check for labels outside the seven defined classes.
    known_labels = set(INTENT_CLASSES)

    unknown_labels = sorted({
        str(label)
        for labels in df["intents_list"]
        for label in labels
        if label not in known_labels
    })

    if unknown_labels:
        warnings.warn(
            f"Unknown intent labels found: {unknown_labels}. "
            "They are not represented in the seven target columns."
        )

    # Validate binary target columns.
    Y = df[INTENT_COLUMNS]

    if Y.isna().any().any():
        raise ValueError(
            "Missing values found in binary intent columns."
        )

    if not Y.isin([0, 1]).all().all():
        raise ValueError(
            "Intent columns must contain only 0 and 1."
        )

    print("Dataset loaded successfully.")
    print(f"Number of sessions: {len(df):,}")

    return df


# ==================================================
# 2. Prepare text representations
# ==================================================

def prepare_text(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare raw and normalized session text."""

    prepared = df.copy()

    prepared["full_session"] = (
        prepared["full_session"]
        .fillna("")
        .astype(str)
    )

    prepared["normalized_session"] = (
        prepared["full_session"]
        .map(normalize_session)
    )

    return prepared


# ==================================================
# 3. Attach Section 1.5 template groups
# ==================================================

def attach_template_groups(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Join existing template-group assignments by session_id."""

    if not TEMPLATE_GROUPS_PATH.exists():
        raise FileNotFoundError(
            f"Template mapping not found: {TEMPLATE_GROUPS_PATH}"
        )

    groups = pd.read_csv(TEMPLATE_GROUPS_PATH)

    required = [
        "session_id",
        "template_id",
        "group_id",
        "coarse_group_id",
    ]

    missing = [
        col for col in required
        if col not in groups.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in template mapping: {missing}"
        )

    if groups["session_id"].duplicated().any():
        raise ValueError(
            "Duplicate session_id values in template mapping."
        )

    prepared = df.merge(
        groups[required],
        on="session_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = prepared["_merge"] != "both"

    if unmatched.any():
        examples = (
            prepared.loc[unmatched, "session_id"]
            .head(10)
            .tolist()
        )

        raise ValueError(
            f"{unmatched.sum():,} sessions have no template group. "
            f"Example session IDs: {examples}"
        )

    prepared = prepared.drop(columns="_merge")

    print(
        f"Template groups attached: "
        f"{prepared['group_id'].nunique():,} groups"
    )

    return prepared


# ==================================================
# 4. Analyze label distribution
# ==================================================

def analyze_label_distribution(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Calculate positive and negative support for each label."""

    Y = df[INTENT_COLUMNS]

    total = len(Y)

    distribution = pd.DataFrame({
        "intent": INTENT_CLASSES,
        "positive_samples": Y.sum().values,
        "negative_samples": total - Y.sum().values,
        "positive_prevalence": Y.mean().values,
    })

    distribution["positive_percentage"] = (
        distribution["positive_prevalence"] * 100
    )

    return distribution


# ==================================================
# 5. Analyze label co-occurrence
# ==================================================

def analyze_label_cooccurrence(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Calculate pairwise label co-occurrence counts."""

    Y = df[INTENT_COLUMNS].astype(int)

    cooccurrence = Y.T @ Y

    cooccurrence.index = INTENT_CLASSES
    cooccurrence.columns = INTENT_CLASSES

    return cooccurrence


# ==================================================
# 6. Analyze label-set sizes
# ==================================================

def analyze_label_set_sizes(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Count sessions with different numbers of intent labels."""

    label_counts = df[INTENT_COLUMNS].sum(axis=1)

    distribution = (
        label_counts.value_counts()
        .sort_index()
        .reindex(range(len(INTENT_CLASSES) + 1), fill_value=0)
    )

    result = pd.DataFrame({
        "number_of_labels": distribution.index,
        "session_count": distribution.values,
    })

    result["percentage"] = (
        result["session_count"] / len(df) * 100
    )

    return result


# ==================================================
# 7. Analyze template-group distribution
# ==================================================

def analyze_template_groups(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Summarize the size and prevalence of template groups."""

    result = (
        df.groupby("group_id")
        .agg(
            sessions=("session_id", "size"),
            templates=("template_id", "nunique"),
        )
        .sort_values("sessions", ascending=False)
    )

    result["session_percentage"] = (
        result["sessions"] / len(df) * 100
    )

    result["cumulative_percentage"] = (
        result["session_percentage"].cumsum()
    )

    return result.reset_index()


# ==================================================
# 8. Overall dataset summary
# ==================================================

def summarize_dataset(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Calculate general dataset statistics."""

    timestamps = df["first_timestamp"]

    summary = {
        "total_sessions": len(df),
        "unique_session_ids": df["session_id"].nunique(),
        "unique_raw_texts": df["full_session"].nunique(),
        "unique_normalized_texts": (
            df["normalized_session"].nunique()
        ),
        "empty_raw_texts": (
            df["full_session"].str.strip().eq("").sum()
        ),
        "empty_normalized_texts": (
            df["normalized_session"].eq("").sum()
        ),
        "missing_timestamps": timestamps.isna().sum(),
        "empty_intent_sets": (
            df[INTENT_COLUMNS].sum(axis=1).eq(0).sum()
        ),
        "number_of_template_groups": (
            df["group_id"].nunique()
        ),
        "number_of_templates": (
            df["template_id"].nunique()
        ),
        "first_timestamp": timestamps.min(),
        "last_timestamp": timestamps.max(),
    }

    return pd.DataFrame(
        list(summary.items()),
        columns=["metric", "value"],
    )


def build_x_y_metadata(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Separate model inputs, multi-label targets, and split metadata.

    X: Text representations.
    Y: Seven binary intent targets.
    metadata: Session IDs, timestamps, and template groups.
    """

    X = df[
        ["full_session", "normalized_session"]
    ].copy()

    Y = df[INTENT_COLUMNS].astype("uint8").copy()

    metadata = df[
        [
            "session_id",
            "first_timestamp",
            "template_id",
            "group_id",
            "coarse_group_id",
        ]
    ].copy()

    assert X.index.equals(Y.index)
    assert X.index.equals(metadata.index)

    return X, Y, metadata


def analyze_group_label_support(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate per-label support and prevalence
    within every template group.
    """

    grouped = df.groupby("group_id")

    support = grouped[INTENT_COLUMNS].agg(["sum", "mean"])

    support.columns = [
        f"{label}_{stat}"
        for label, stat in support.columns
    ]

    support.insert(
        0,
        "sessions",
        grouped.size()
    )

    return support.reset_index()


# ==================================================
# 9. Main preparation pipeline
# ==================================================

def main() -> None:

    print("\nLoading dataset...")
    df = load_and_validate_data()

    print("\nPreparing text...")
    df = prepare_text(df)

    print("\nAttaching template groups...")
    df = attach_template_groups(df)

    X, Y, metadata = build_x_y_metadata(df)

    group_label_support = analyze_group_label_support(df)

    group_label_support.to_csv(
        OUTPUT_DATA_DIR / "group_label_support.csv",
        index=False,
    )

    print("\n=== Model Input and Target Shapes ===")
    print(f"X: {X.shape}")
    print(f"Y: {Y.shape}")
    print(f"Metadata: {metadata.shape}")

    print("\nAnalyzing label distribution...")
    label_distribution = analyze_label_distribution(df)

    print("\nAnalyzing label co-occurrence...")
    cooccurrence = analyze_label_cooccurrence(df)

    print("\nAnalyzing label-set sizes...")
    label_set_sizes = analyze_label_set_sizes(df)

    print("\nAnalyzing template groups...")
    group_distribution = analyze_template_groups(df)

    print("\nSummarizing dataset...")
    dataset_summary = summarize_dataset(df)

    # Save outputs.
    dataset_summary.to_csv(
        OUTPUT_DATA_DIR / "dataset_summary.csv",
        index=False,
    )

    label_distribution.to_csv(
        OUTPUT_DATA_DIR / "label_distribution.csv",
        index=False,
    )

    cooccurrence.to_csv(
        OUTPUT_DATA_DIR / "label_cooccurrence.csv",
    )

    label_set_sizes.to_csv(
        OUTPUT_DATA_DIR / "label_set_sizes.csv",
        index=False,
    )

    group_distribution.to_csv(
        OUTPUT_DATA_DIR / "group_distribution.csv",
        index=False,
    )

    df.to_parquet(
        OUTPUT_DATA_DIR / "prepared_data.parquet",
        index=False,
    )

    # Print important results.
    print("\n=== Dataset Summary ===")
    print(dataset_summary.to_string(index=False))

    print("\n=== Intent Distribution ===")
    print(label_distribution.to_string(index=False))

    print("\n=== Label-set Sizes ===")
    print(label_set_sizes.to_string(index=False))

    print("\n=== Largest Template Groups ===")
    print(group_distribution.head(15).to_string(index=False))

    print(
        f"\nOutputs saved to: {OUTPUT_DATA_DIR}"
    )


if __name__ == "__main__":
    main()
