"""
Automated Verification Audit for generate_data.py Outputs
---------------------------------------------------------
Validates schema integrity, strict zero-leakage across splits, psychometric
coherence bounds, internal consistency, and split-level subtype coverage.

Usage:
    python verify_data.py --data-dir .
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from generate_data import _cronbach_alpha, _quick_shortcut_audit, _spearman_brown
from schema import (
    ALL_CONSTRUCT_IDS,
    CHALLENGE_SUBTYPES,
    CONSTRUCTS,
    get_construct_items,
    validate_benchmark_df,
)

HEALTHY_TARGET_SUBTYPES = {
    "literal_praise",
    "hard_neg_silver_lining",
    "hard_neg_hyperbolic_enthusiasm",
}


def verify_generated_outputs(data_dir: Path) -> bool:
    resp_df = pd.read_csv(data_dir / "respondents.csv")
    full_df = pd.read_csv(data_dir / "benchmark_full.csv")
    split_dfs = {sp: pd.read_csv(data_dir / f"{sp}.csv") for sp in ("train", "val", "test")}

    failures: list[str] = []

    # 1. Schema + strict zero-leakage validation via schema.py
    report = validate_benchmark_df(full_df)
    if not report.is_valid:
        failures.extend(report.errors)

    # 2. Split CSVs reconstruct benchmark_full.csv identically
    reconstructed = pd.concat(split_dfs.values(), ignore_index=True)
    if len(reconstructed) != len(full_df):
        failures.append(f"Split row sum ({len(reconstructed)}) != benchmark_full ({len(full_df)}).")
    if set(reconstructed["comment_id"]) != set(full_df["comment_id"]):
        failures.append("comment_id mismatch between split CSVs and benchmark_full.csv.")
    for sp, sdf in split_dfs.items():
        if not (sdf["split"] == sp).all():
            failures.append(f"{sp}.csv contains rows with wrong split label.")

    # 3. Respondent referential integrity
    orphan_resps = set(full_df["response_id"]) - set(resp_df["response_id"])
    if orphan_resps:
        failures.append(f"{len(orphan_resps)} response_ids in benchmark_full missing from respondents.csv.")

    # 4. Every split must cover all 11 challenge subtypes
    expected_subtypes = set(CHALLENGE_SUBTYPES.keys())
    for sp, sdf in split_dfs.items():
        missing_st = expected_subtypes - set(sdf["challenge_subtype"].unique())
        if missing_st:
            failures.append(f"Split '{sp}' is missing challenge subtypes: {sorted(missing_st)}")

    # 5. Psychometric coherence bounds (healthy subtypes >= 60, strained subtypes <= 50)
    healthy_mask = full_df["challenge_subtype"].isin(HEALTHY_TARGET_SUBTYPES)
    bad_healthy = int((full_df.loc[healthy_mask, "target_construct_health"] < 60.0).sum())
    bad_strained = int((full_df.loc[~healthy_mask, "target_construct_health"] > 50.0).sum())
    if bad_healthy > 0:
        failures.append(f"{bad_healthy} healthy-target rows have target_construct_health < 60.")
    if bad_strained > 0:
        failures.append(f"{bad_strained} strained-target rows have target_construct_health > 50.")

    # 6. Target-construct health arithmetic consistency
    computed_target_h = [
        float(row[f"health_{row['target_construct']}"])
        for _, row in full_df.iterrows()
    ]
    max_diff = float(np.max(np.abs(full_df["target_construct_health"].to_numpy() - np.array(computed_target_h))))
    if max_diff > 1e-6:
        failures.append(f"target_construct_health deviates from health_<target_construct> by {max_diff:.6f}.")

    # 7. Internal consistency check
    reliabilities: dict[str, float] = {}
    for cid in ALL_CONSTRUCT_IDS:
        cols = get_construct_items(cid)
        rel = _spearman_brown(resp_df[cols]) if len(cols) == 2 else _cronbach_alpha(resp_df[cols])
        reliabilities[cid] = round(rel, 3)
        if np.isnan(rel) or rel < 0.65:
            failures.append(f"Low internal consistency for {cid}: {rel:.3f}")

    # 8. Anti-shortcut check
    shortcut_audit = _quick_shortcut_audit(full_df)
    for name, metrics in shortcut_audit.items():
        if metrics["f1"] >= 0.85:
            failures.append(f"Shortcut baseline '{name}' achieved unexpectedly high F1={metrics['f1']:.3f}.")

    print("=" * 80)
    print("DATA VERIFICATION GATE SUMMARY")
    print("=" * 80)
    print(f"Schema & Leakage Valid : {report.is_valid}")
    print(f"Leakage Overlaps       : resp={report.respondent_leakage_pairs}, "
          f"family={report.template_leakage_pairs}, text={report.exact_text_leakage_pairs}")
    print(f"Sarcasm Rate           : {report.sarcasm_rate_pct:.2f}%")
    print(f"Min/Max Reliability    : {min(reliabilities.values()):.3f} / {max(reliabilities.values()):.3f}")
    print("Anti-Shortcut Audit    :", shortcut_audit)
    print("\nSubtype counts by split:")
    print(pd.crosstab(full_df["challenge_subtype"], full_df["split"], margins=True).to_string())

    if failures:
        print("\n[FAILED] Verification errors:")
        for f in failures:
            print(f"  - {f}")
        return False

    print("\n[PASSED] All data verification gates succeeded.")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    ok = verify_generated_outputs(args.data_dir)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()