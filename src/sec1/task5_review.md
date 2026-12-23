# Section 1, Task 5 — Near-duplicate shell templates

The project asks for a text-only rule and inspected examples. The binary term
representation follows the preprocessing lecture (slides 80–84). Jaccard,
leader assignment and the threshold are our design choices. The validation
lecture (slide 48) motivates checking overlap across group boundaries.

## Rule

All 233,035 recorded texts are distinct. Task 4 normalization yields 1,325
distinct strings. For each string we collect whitespace tokens and adjacent
token pairs, counting presence once. Pairs preserve local order. Jaccard divides
the number of shared features by the size of their union. Repetitions and
long-range order can disappear. Whitespace splitting can split quoted arguments.

Visit strings in descending frequency, breaking ties by length and then
lexicographic order. Reuse the first group for identical feature sets.
Otherwise choose the most similar existing leader, preferring the earliest
leader on ties. Start a group if no leader scores at least 0.8. Every member
meets its leader's cutoff. This limits chaining but makes results order-dependent.
Only text determines membership. IDs locate examples and timestamps describe
activity after assignment. Intent annotations are never loaded.

## Inspected examples

* Sessions 754 and 757 differ in a credential value. Their surrounding sequence
  is unchanged. Both map to template 6 and group 1, as expected (Jaccard 1).
* Sessions 19209 and 10391 share system inspection steps. The latter also
  decodes and runs an encoded block. This additional stage warrants separate
  groups for this analysis (0.75974, groups 0 and 1).
* A limitation surfaced in the initial run. Templates 15 and 134 had identical
  binary features yet received different leaders. Reusing the first assignment
  fixes this inconsistency. Equal features still cannot establish identical
  behavior. Masking can hide differences in payloads and file permissions.

## Sensitivity on this dataset

The last column counts unordered pairs of **distinct templates** scoring at
least 0.8 that land in different groups. The denominator is always 3,258.

| Leader cutoff | Groups | Largest share | Similar pairs separated |
|---|---:|---:|---:|
| 0.6 | 830 | 91.42% | 77 |
| 0.7 | 914 | 88.40% | 551 |
| 0.8 | 986 | 52.31% | 923 |
| 0.9 | 1,073 | 52.02% | 1,755 |

We use 0.8 as the first tested cutoff that separates the two dominant
templates while retaining more similar pairs together than 0.9. This is an
exploratory choice based on inspected examples. At 0.8, 872 groups contain
one session and the top three cover 98.46%. The highest cross-group score is
0.99219. Keeping group IDs disjoint can still leave near-duplicates across
partitions. Measure actual overlap after splitting. The 0.6 alternative
concentrates over 91% of sessions in one group, limiting balanced splits.

Shared scripts may be copied or reused independently. Neither text overlap
nor timing identifies a common attacker or campaign. Counts refer to recorded
distinct texts and cannot establish attack frequency.

Run from the repository root with the project requirements installed.

```sh
python -m src.sec1.near_duplicate_templates --data data/raw/ssh_attacks.parquet
```

Omit the data option for the standard repository location. Inspect
`reviewed_pairs.csv`, `borderline_pairs.csv` and `threshold_sweep.csv` under
`data/processed/task5_templates/`. The two reviewed pairs are illustrative
checks on the supplied dataset, not a labeled accuracy estimate.
