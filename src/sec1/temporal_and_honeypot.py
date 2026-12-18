from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.config import FIGURES_SEC1_DIR, INTENT_CLASSES, PROCESSED_DATA_DIR
from src.data_loader import load_ssh_dataset

OUTPUT_FIG_DIR = FIGURES_SEC1_DIR / "task2_temporal"
OUTPUT_DATA_DIR = PROCESSED_DATA_DIR / "task2_temporal"
OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_intent_columns(df: pd.DataFrame) -> list[str]:
    cols = [f"intent_{c.lower().replace(' ', '_')}" for c in INTENT_CLASSES]
    return [c for c in cols if c in df.columns]


def prepare_temporal_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare timestamps and temporal features for analysis."""
    valid = df.dropna(subset=["first_timestamp"]).copy()

    valid["hour"] = valid["first_timestamp"].dt.hour
    valid["weekday"] = valid["first_timestamp"].dt.dayofweek
    valid["month"] = valid["first_timestamp"].dt.month
    valid["year"] = valid["first_timestamp"].dt.year

    valid["week"] = (
        valid["first_timestamp"]
        .dt.tz_localize(None)
        .dt.to_period("W")
        .dt.start_time
    )

    valid["month_period"] = (
        valid["first_timestamp"]
        .dt.tz_localize(None)
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    return valid


def summarize_population_and_uniqueness(df: pd.DataFrame) -> dict:
    parsed_ts = pd.to_datetime(
        df["first_timestamp"], utc=True, format="ISO8601", errors="coerce"
    ).dropna()
    unique_texts = df["full_session"].nunique(dropna=False)
    unique_sessions = (
        df["session_id"].nunique(dropna=False) if "session_id" in df.columns else len(df)
    )

    min_ts = parsed_ts.min() if not parsed_ts.empty else None
    max_ts = parsed_ts.max() if not parsed_ts.empty else None

    return {
        "total_rows": int(len(df)),
        "unique_session_ids": int(unique_sessions),
        "unique_full_session_texts": int(unique_texts),
        "duplicate_text_ratio": float(1.0 - (unique_texts / max(len(df), 1))),
        "null_or_unparsed_timestamps": int(len(df) - len(parsed_ts)),
        "min_timestamp": min_ts.isoformat() if pd.notna(min_ts) else None,
        "max_timestamp": max_ts.isoformat() if pd.notna(max_ts) else None,
    }


def plot_sessions_by_weekday(df: pd.DataFrame, out_path: Path) -> None:
    days = ["Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"]

    daily = df.groupby("weekday").size().reindex(range(7), fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.bar(days, daily.values)

    ax.set_title("SSH Sessions by Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Number of Sessions")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sessions_by_hour(df: pd.DataFrame, out_path: Path) -> None:
    hourly = df.groupby("hour").size().reindex(range(24), fill_value=0)

    fig, ax = plt.subplots(figsize=(11, 4.5))

    ax.bar(hourly.index, hourly.values, width=0.8)

    ax.set_title("SSH Sessions by Hour of Day")
    ax.set_xlabel("Hour (UTC)")
    ax.set_ylabel("Number of Sessions")
    ax.set_xticks(range(24))
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_weekly_series(df: pd.DataFrame, intent_cols: list[str]) -> pd.DataFrame:
    valid = df.dropna(subset=["first_timestamp"]).copy()
    valid["week"] = (
        valid["first_timestamp"]
        .dt.tz_localize(None)
        .dt.to_period("W")
        .dt.start_time
    )

    grouped = valid.groupby("week").agg(
        session_count=("full_session", "size"),
        unique_text_count=("full_session", "nunique"),
        avg_intents_per_session=("num_intents", "mean") if "num_intents" in valid.columns else ("full_session", "size"),
    )

    if intent_cols:
        intent_counts = valid.groupby("week")[intent_cols].sum()
        intent_shares = intent_counts.div(grouped["session_count"], axis=0)
        intent_shares.columns = [f"{c}_share" for c in intent_shares.columns]
        out = pd.concat([grouped, intent_counts, intent_shares], axis=1)
    else:
        out = grouped

    return out.sort_index()


def plot_weekly_attack_types(
    df: pd.DataFrame,
    intent_cols: list[str],
    out_path: Path
) -> None:
    if not intent_cols:
        return

    weekly = df.groupby("week")[intent_cols].sum().sort_index()

    weekly.columns = [
        c.replace("intent_", "").replace("_", " ").title()
        for c in weekly.columns
    ]

    fig, ax = plt.subplots(figsize=(13, 6))

    weekly.plot(
        ax=ax,
        marker="o",
        markersize=2.5,
        linewidth=1.3
    )

    ax.axvline(
        pd.Timestamp("2019-11-01"),
        color="red",
        linestyle=":",
        linewidth=1.3,
        label="Nov 1, 2019 (Honeypot upgrade)"
    )

    ax.set_title("Weekly SSH Attack Intent Counts")
    ax.set_xlabel("Week")
    ax.set_ylabel("Number of Sessions")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_weekly_attack_composition(
    df: pd.DataFrame,
    intent_cols: list[str],
    out_path: Path
) -> None:
    if not intent_cols:
        return

    weekly_counts = df.groupby("week")[intent_cols].sum().sort_index()
    weekly_sessions = df.groupby("week").size()

    weekly_shares = weekly_counts.div(weekly_sessions, axis=0)

    weekly_shares.columns = [
        c.replace("intent_", "").replace("_", " ").title()
        for c in weekly_shares.columns
    ]

    fig, ax = plt.subplots(figsize=(13, 6))

    weekly_shares.plot.area(
        ax=ax,
        alpha=0.75,
        linewidth=0
    )

    ax.axvline(
        pd.Timestamp("2019-11-01"),
        color="red",
        linestyle=":",
        linewidth=1.3,
        label="Nov 1, 2019 (Honeypot upgrade)"
    )

    ax.set_title("Weekly Attack Intent Composition")
    ax.set_xlabel("Week")
    ax.set_ylabel("Intent Labels per Session")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_monthly_sessions(df: pd.DataFrame, out_path: Path) -> None:
    monthly = (
        df.groupby("month_period")
        .size()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(12, 4.5))

    ax.plot(
        monthly.index,
        monthly.values,
        marker="o",
        markersize=3,
        linewidth=1.3
    )

    nov_2019 = pd.Timestamp("2019-11-01")
    ax.axvline(
        nov_2019,
        color="red",
        linestyle=":",
        linewidth=1.3,
        label="Nov 1, 2019 (Honeypot upgrade window)"
    )

    ax.set_title("Monthly SSH Session Volume")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Sessions")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_yearly_sessions(df: pd.DataFrame, out_path: Path) -> None:
    yearly = (
        df.groupby("year")
        .size()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.bar(yearly.index.astype(str), yearly.values)

    ax.set_title("Annual SSH Session Volume")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Sessions")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_session_volume(weekly_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(weekly_df.index, weekly_df["session_count"], marker="o", markersize=3, label="Total sessions / week")
    ax.plot(
        weekly_df.index,
        weekly_df["unique_text_count"],
        marker="x",
        markersize=3,
        linestyle="--",
        label="Unique session texts / week",
    )

    nov_2019 = pd.Timestamp("2019-11-01", tz=weekly_df.index.tz)
    ax.axvline(nov_2019, color="red", linestyle=":", linewidth=1.3, label="Nov 1, 2019 (Honeypot upgrade window)")

    ax.set_title("SSH Sessions Over Time (Weekly)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_intent_shares(weekly_df: pd.DataFrame, intent_cols: list[str], out_path: Path) -> None:
    share_cols = [f"{c}_share" for c in intent_cols if f"{c}_share" in weekly_df.columns]
    if not share_cols:
        return

    plot_df = weekly_df[share_cols].copy()
    plot_df.columns = [c.replace("intent_", "").replace("_share", "").replace("_", " ").title() for c in share_cols]

    fig, ax = plt.subplots(figsize=(11, 5))
    plot_df.plot(ax=ax, marker="o", markersize=2.5, linewidth=1.3)

    nov_2019 = pd.Timestamp("2019-11-01", tz=plot_df.index.tz)
    ax.axvline(nov_2019, color="red", linestyle=":", linewidth=1.3, label="Nov 1, 2019")

    ax.set_title("Intent Composition Over Time (Share of Weekly Sessions)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Proportion of Sessions")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize_before_after_nov2019(df: pd.DataFrame, intent_cols: list[str]) -> pd.DataFrame:
    valid = df.dropna(subset=["first_timestamp"]).copy()
    cutoff = pd.Timestamp("2019-11-01", tz=valid["first_timestamp"].dt.tz)
    valid["period"] = valid["first_timestamp"].apply(lambda t: "before_2019_11_01" if t < cutoff else "from_2019_11_01")

    rows = []
    for period, grp in valid.groupby("period"):
        n_days = max((grp["first_timestamp"].max() - grp["first_timestamp"].min()).days, 1)
        row = {
            "period": period,
            "sessions": int(len(grp)),
            "unique_texts": int(grp["full_session"].nunique()),
            "sessions_per_day": float(len(grp) / n_days),
        }
        for col in intent_cols:
            row[f"{col}_share"] = float(grp[col].mean())
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    df = load_ssh_dataset(add_binary_intents=True)
    intent_cols = get_intent_columns(df)

    # Prepare temporal features
    temporal_df = prepare_temporal_data(df)

    # Population and uniqueness statistics
    stats = summarize_population_and_uniqueness(df)

    print("=== Population & Uniqueness Summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Weekly analysis
    weekly_df = build_weekly_series(temporal_df, intent_cols)
    weekly_df.to_csv(
        OUTPUT_DATA_DIR / "weekly_sessions_and_intents.csv"
    )

    # Before / after honeypot upgrade
    period_df = summarize_before_after_nov2019(
        temporal_df, intent_cols
    )
    period_df.to_csv(
        OUTPUT_DATA_DIR / "before_after_nov2019.csv",
        index=False
    )

    print("\n=== Before vs. From Nov 1, 2019 ===")
    print(period_df.to_string(index=False))

    # Existing weekly plots
    plot_session_volume(
        weekly_df,
        OUTPUT_FIG_DIR / "weekly_session_volume.png"
    )

    plot_intent_shares(
        weekly_df,
        intent_cols,
        OUTPUT_FIG_DIR / "weekly_intent_shares.png"
    )

    # New temporal distribution plots
    plot_sessions_by_hour(
        temporal_df,
        OUTPUT_FIG_DIR / "sessions_by_hour.png"
    )

    plot_sessions_by_weekday(
        temporal_df,
        OUTPUT_FIG_DIR / "sessions_by_weekday.png"
    )

    plot_monthly_sessions(
        temporal_df,
        OUTPUT_FIG_DIR / "monthly_sessions.png"
    )

    plot_yearly_sessions(
        temporal_df,
        OUTPUT_FIG_DIR / "yearly_sessions.png"
    )

    # New attack-type evolution plots
    plot_weekly_attack_types(
        temporal_df,
        intent_cols,
        OUTPUT_FIG_DIR / "weekly_attack_types.png"
    )

    plot_weekly_attack_composition(
        temporal_df,
        intent_cols,
        OUTPUT_FIG_DIR / "weekly_attack_composition.png"
    )

    print(f"\nSaved outputs to {OUTPUT_DATA_DIR}")
    print(f"Figures saved to {OUTPUT_FIG_DIR}")


if __name__ == "__main__":
    main()



if __name__ == "__main__":
    main()