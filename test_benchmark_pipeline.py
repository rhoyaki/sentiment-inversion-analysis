"""
Self-Verification Suite for benchmark_pipeline.py
-------------------------------------------------
Tests:
  1. Hard failure when oracle/label columns are passed to feature extraction.
  2. Every non-oracle model drops forbidden columns and produces valid [0, 1] probabilities.
  3. Slice evaluation correctly reports Recall on positive-only slices and FPR on hard_negatives.
  4. Deterministic reproducibility across identical seeds.
  5. End-to-end execution on the generated CSVs with output artifact verification.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_pipeline import (
    FORBIDDEN_ORACLE_COLUMNS,
    MultimodalEarlyFusionLR,
    MultimodalInteractionGBDT,
    MultimodalLateFusionStack,
    NaiveScoreMismatchHeuristic,
    TabularOnlyModel,
    TextOnlyTfidfModel,
    assert_no_oracle_columns,
    evaluate_sentiment_correction,
    evaluate_slices,
    extract_surface_and_alignment_features,
    run_benchmark,
)


def test_oracle_guard_blocks_leakage() -> None:
    for col in ("target_construct", "target_construct_health", "quadrant", "is_sarcastic", "true_sentiment"):
        raised = False
        try:
            assert_no_oracle_columns(["comment_text", col], allow_oracle=False)
        except ValueError:
            raised = True
        assert raised, f"Guard failed to block forbidden column: {col}"


def test_models_never_see_forbidden_columns() -> None:
    train_df = pd.read_csv("train.csv").head(160)
    val_df = pd.read_csv("val.csv").head(60)
    y_tr = train_df["is_sarcastic"].to_numpy()

    models = [
        NaiveScoreMismatchHeuristic(),
        TextOnlyTfidfModel(seed=7, use_prompt_context=False),
        TextOnlyTfidfModel(seed=7, use_prompt_context=True),
        TabularOnlyModel(seed=7),
        MultimodalEarlyFusionLR(seed=7, is_oracle=False),
        MultimodalInteractionGBDT(seed=7, svd_dim=8),
        MultimodalLateFusionStack(seed=7, n_splits=3),
    ]

    for m in models:
        sanitized = m._sanitize(train_df)
        assert not (set(sanitized.columns) & FORBIDDEN_ORACLE_COLUMNS), f"{m.name} retained forbidden columns"
        m.fit(train_df, y_tr)
        probs = m.predict_proba(val_df)
        assert probs.shape == (len(val_df),), f"{m.name} returned wrong probability shape"
        assert np.all(np.isfinite(probs)), f"{m.name} returned NaN/Inf probabilities"
        assert np.all((probs >= 0.0) & (probs <= 1.0)), f"{m.name} probabilities out of [0, 1]"


def test_slice_metrics_semantics() -> None:
    test_df = pd.read_csv("test.csv")
    all_ones = np.ones(len(test_df), dtype=int)
    all_zeros = np.zeros(len(test_df), dtype=int)

    res_ones = evaluate_slices(test_df, all_ones)
    assert res_ones["deadpan_sarcasm"]["detection_recall"] == 1.0
    assert res_ones["hard_negatives"]["false_positive_rate"] == 1.0

    res_zeros = evaluate_slices(test_df, all_zeros)
    assert res_zeros["deadpan_sarcasm"]["detection_recall"] == 0.0
    assert res_zeros["hard_negatives"]["false_positive_rate"] == 0.0


def test_sentiment_correction_bounds() -> None:
    test_df = pd.read_csv("test.csv")
    perfect_sarc = test_df["is_sarcastic"].to_numpy()
    metrics = evaluate_sentiment_correction(test_df, perfect_sarc)
    assert metrics["corrected_sentiment_acc"] >= metrics["raw_sentiment_acc"]
    assert metrics["corrected_dept_pos_mae_pp"] <= metrics["raw_dept_pos_mae_pp"]


def test_end_to_end_reproducibility() -> None:
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        lb1 = run_benchmark(Path("."), Path(d1), seed=42, n_boot=30, include_oracle=True)
        lb2 = run_benchmark(Path("."), Path(d2), seed=42, n_boot=30, include_oracle=True)

        assert (Path(d1) / "leaderboard.csv").exists()
        assert (Path(d1) / "test_predictions.csv").exists()
        assert (Path(d1) / "detailed_results.json").exists()
        assert lb1["test_f1"].equals(lb2["test_f1"]), "Pipeline is non-deterministic across identical seeds"
        assert len(lb1) == 8, f"Expected 7 models + 1 oracle, got {len(lb1)}"


if __name__ == "__main__":
    for fn in (
        test_oracle_guard_blocks_leakage,
        test_models_never_see_forbidden_columns,
        test_slice_metrics_semantics,
        test_sentiment_correction_bounds,
        test_end_to_end_reproducibility,
    ):
        fn()
        print(f"[PASS] {fn.__name__}")
    print("\nAll benchmark verification tests passed.")