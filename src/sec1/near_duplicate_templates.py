"""Section 1, Task 5: near-duplicate templates, found from text only.

Grouping rule (no intent labels, no timestamps):
1. Normalize each session (src/sec1/representations.py). Equal results share a template.
2. Describe a template by its set of whitespace tokens and adjacent token pairs.
3. Visit templates from most to least frequent. Reuse the first assignment for an
   identical feature set. Otherwise join the most similar existing group
   leader if Jaccard similarity >= THRESHOLD, otherwise become a new leader.
   Comparing with leaders only avoids the chaining of single-linkage clustering.

Run from the repository root:  python -m src.sec1.near_duplicate_templates
"""
import re
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.config import FIGURES_SEC1_DIR, PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_PATH
from src.sec1.representations import normalize_session

OUTPUT_FIG_DIR = FIGURES_SEC1_DIR / "task5_templates"
OUTPUT_DATA_DIR = PROCESSED_DATA_DIR / "task5_templates"

# 0.8 separates the two largest templates (similarity about 0.76): one only changes the
# password and collects system information, the other also decodes and runs a payload.
THRESHOLD = 0.8
COARSE_THRESHOLD = 0.6   # sensitivity check, no guarantee of separation
SWEEP = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

_PAYLOAD = re.compile(r"[A-Za-z0-9+/]{100,}={0,2}")


def jaccard_matrix(templates: list[str]) -> np.ndarray:
    """Exact pairwise Jaccard similarity; feasible because there are few distinct templates."""
    X = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                        ngram_range=(1, 2), binary=True, dtype=np.float64).fit_transform(templates)
    shared = (X @ X.T).toarray()
    size = shared.diagonal()
    union = size[:, None] + size[None, :] - shared
    return np.divide(shared, union, out=np.eye(len(size)), where=union > 0)


def group_templates(similarity: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Leader clustering. Rows must be ordered by descending frequency."""
    leaders, groups = [], np.empty(len(similarity), dtype=int)
    for i, row in enumerate(similarity):
        # A later leader can otherwise split identical feature sets. The first
        # match already meets the leader cutoff for this identical signature.
        equivalent = np.flatnonzero(row[:i] == 1.0)
        if equivalent.size:
            groups[i] = groups[equivalent[0]]
            continue
        if leaders:
            best = int(row[leaders].argmax())
            if row[leaders[best]] >= threshold:
                groups[i] = best
                continue
        groups[i] = len(leaders)
        leaders.append(i)
    return groups, np.array(leaders)


def threshold_sweep(similarity: np.ndarray, counts: np.ndarray) -> pd.DataFrame:
    rows = []
    # Hold the audit criterion fixed so different grouping rules are comparable.
    i, j = np.where(np.triu(similarity >= THRESHOLD, k=1))
    for threshold in SWEEP:
        groups, leaders = group_templates(similarity, threshold)
        sizes = np.sort(np.bincount(groups, weights=counts))[::-1]
        rows.append({"threshold": threshold, "groups": len(leaders),
                     "audit_jaccard": THRESHOLD, "similar_template_pairs": len(i),
                     "similar_pairs_across_groups": int(np.sum(groups[i] != groups[j])),
                     "largest_templates_together": bool(groups[0] == groups[1]),
                     "one_session_groups": int((sizes == 1).sum()),
                     "largest_group_pct": 100 * sizes[0] / counts.sum(),
                     "top3_groups_pct": 100 * sizes[:3].sum() / counts.sum()})
    return pd.DataFrame(rows)


def raw_jaccard(a: str, b: str, n: int = 5) -> float:
    """Character 5-gram similarity of the original texts, as a no-normalization reference."""
    A, B = ({t[i:i + n] for i in range(max(1, len(t) - n + 1))} for t in (a, b))
    return len(A & B) / len(A | B)


def summarize_groups(df: pd.DataFrame, leaders: np.ndarray, templates: list[str]) -> pd.DataFrame:
    payloads = df["full_session"].map(lambda t: frozenset(_PAYLOAD.findall(t)))
    table = df.groupby("group_id").agg(
        sessions=("session_id", "size"), templates=("template_id", "nunique"),
        first_seen=("first_timestamp", "min"), last_seen=("first_timestamp", "max"),
        active_days=("first_timestamp", lambda s: s.dt.date.nunique()))
    table["distinct_payloads"] = payloads.groupby(df["group_id"]).agg(lambda s: len(frozenset().union(*s)))
    table["leader_template"] = [templates[i] for i in leaders[table.index]]
    return table.sort_values("sessions", ascending=False)


def borderline_pairs(similarity, groups, leaders, templates, counts, df) -> pd.DataFrame:
    """Template pairs closest to the threshold on both sides, for manual inspection."""
    to_leader = similarity[np.arange(len(groups)), leaders[groups]]
    joined = [(i, leaders[groups[i]]) for i in np.argsort(to_leader)
              if i != leaders[groups[i]]][:15]
    # Inspect all cross-group pairs, including non-leaders above the cutoff.
    a, b = np.where(np.triu(groups[:, None] != groups[None, :], k=1))
    scores = similarity[a, b]
    split = [(a[k], b[k]) for k in np.argsort(-scores, kind="stable")[:15]]
    below = np.flatnonzero(scores < THRESHOLD)
    near = [(a[k], b[k]) for k in below[np.argsort(-scores[below], kind="stable")[:15]]]
    example = df.drop_duplicates("template_id").set_index("template_id")["session_id"]
    return pd.DataFrame([
        {"decision": decision, "similarity": similarity[i, j], "sessions_a": counts[i], "sessions_b": counts[j],
         "group_a": groups[i], "group_b": groups[j],
         "example_session_a": example[i], "example_session_b": example[j],
         "template_a": templates[i], "template_b": templates[j]}
        for decision, pairs in (("joined", joined), ("kept apart", split),
                                ("apart below cutoff", near)) for i, j in pairs])


def plot_overview(sweep, table, within, between, out_path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].plot(sweep["threshold"], sweep["groups"], marker="o", color="#4C72B0", label="all groups")
    axes[0].plot(sweep["threshold"], sweep["one_session_groups"], marker="o", color="#DD8452", label="one-session groups")
    axes[0].axvline(THRESHOLD, color="grey", ls="--", lw=1)
    axes[0].set(xlabel="Jaccard threshold (dashed: chosen)", ylabel="Number of groups", ylim=(0, None))
    axes[0].legend(frameon=False)

    coverage = 100 * table["sessions"].cumsum() / table["sessions"].sum()
    axes[1].plot(np.arange(1, len(coverage) + 1), coverage.to_numpy(), color="#4C72B0")
    axes[1].set_xscale("log")
    axes[1].set(xlabel="Largest groups included (log scale)", ylabel="Sessions covered (%)", ylim=(0, 102))

    bins = np.linspace(0, 1, 41)
    axes[2].hist(within, bins=bins, alpha=0.7, color="#55A868", label="same group")
    axes[2].hist(between, bins=bins, alpha=0.7, color="#C44E52", label="different groups")
    axes[2].set(xlabel="Raw-text similarity (character 5-gram Jaccard)", ylabel="Session pairs")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_timeline(df: pd.DataFrame, table: pd.DataFrame, out_path, top: int = 8) -> None:
    """Weekly activity of the largest groups: long, overlapping spans do not identify one actor."""
    week = df["first_timestamp"].dt.tz_localize(None).dt.to_period("W").dt.start_time
    weekly = (df.assign(week=week).groupby(["group_id", "week"]).size()
              .unstack(fill_value=0).reindex(table.index[:top]))
    weekly = weekly.reindex(columns=pd.date_range(week.min(), week.max(), freq="7D"), fill_value=0)
    fig, ax = plt.subplots(figsize=(12, 4))
    image = ax.imshow(np.ma.masked_equal(np.log10(weekly.clip(lower=0.1)), -1), aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(weekly)), [f"group {g} ({table.loc[g, 'sessions']:,})" for g in weekly.index])
    ticks = range(0, weekly.shape[1], 4)
    ax.set_xticks(ticks, [weekly.columns[t].strftime("%Y-%m-%d") for t in ticks], rotation=45, ha="right")
    ax.set_xlabel("Week starting")
    fig.colorbar(image, label="Sessions per week (log10)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=RAW_DATA_PATH)
    args = parser.parse_args()
    OUTPUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Read only text and metadata. Time is used solely for descriptive output.
    df = pd.read_parquet(args.data, columns=["session_id", "full_session", "first_timestamp"])
    df["full_session"] = df["full_session"].fillna("").astype(str)
    df["first_timestamp"] = pd.to_datetime(df["first_timestamp"], utc=True, errors="coerce")
    df["template"] = df["full_session"].map(normalize_session)
    frequency = df["template"].value_counts()
    templates = sorted(frequency.index, key=lambda t: (-frequency[t], len(t), t))
    counts = frequency[templates].to_numpy()
    df["template_id"] = df["template"].map({t: i for i, t in enumerate(templates)})

    similarity = jaccard_matrix(templates)
    sweep = threshold_sweep(similarity, counts)
    groups, leaders = group_templates(similarity, THRESHOLD)
    coarse_groups, _ = group_templates(similarity, COARSE_THRESHOLD)
    df["group_id"] = groups[df["template_id"]]
    df["coarse_group_id"] = coarse_groups[df["template_id"]]

    table = summarize_groups(df, leaders, templates)
    pairs = borderline_pairs(similarity, groups, leaders, templates, counts, df)
    # These manually inspected pairs are diagnostics only. Never use IDs to group.
    by_id = df.set_index("session_id")["template_id"]
    checks = []
    for a, b, expected in [(754, 757, True), (19209, 10391, False)]:
        if a in by_id.index and b in by_id.index:
            i, j = by_id[a], by_id[b]
            checks.append({"session_a": a, "session_b": b, "expected_same": expected,
                           "observed_same": groups[i] == groups[j],
                           "template_jaccard": similarity[i, j]})
    pd.DataFrame(checks).to_csv(OUTPUT_DATA_DIR / "reviewed_pairs.csv", index=False)

    rng = np.random.default_rng(RANDOM_SEED)
    texts, ids = df["full_session"].to_numpy(), df["group_id"].to_numpy()
    within, between = [], []
    for _ in range(100_000):
        if len(within) == len(between) == 1000:
            break
        i, j = rng.integers(len(df), size=2)
        target = within if ids[i] == ids[j] else between
        if i != j and len(target) < 1000:
            target.append(raw_jaccard(texts[i], texts[j]))

    df[["session_id", "template_id", "group_id", "coarse_group_id"]].to_csv(
        OUTPUT_DATA_DIR / "session_groups.csv", index=False)
    table.to_csv(OUTPUT_DATA_DIR / "group_summary.csv")
    sweep.to_csv(OUTPUT_DATA_DIR / "threshold_sweep.csv", index=False)
    pairs.to_csv(OUTPUT_DATA_DIR / "borderline_pairs.csv", index=False)
    plot_overview(sweep, table, within, between, OUTPUT_FIG_DIR / "grouping_overview.png")
    plot_timeline(df, table, OUTPUT_FIG_DIR / "largest_groups_over_time.png")

    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(f"Sessions: {len(df):,} | exact duplicate texts: {df['full_session'].duplicated().sum():,}")
    print(f"Templates after normalization: {len(templates):,} | groups at {THRESHOLD}: {len(leaders):,}")
    print("\nThreshold sweep\n" + sweep.round(1).to_string(index=False))
    print("\nLargest groups\n" + table.drop(columns="leader_template").head(10).to_string())
    print(f"\nRaw similarity, median: same group {np.median(within):.2f}, different groups {np.median(between):.2f}")
    print(f"Similarity of the two largest templates: {similarity[0, 1]:.3f}")


if __name__ == "__main__":
    main()
