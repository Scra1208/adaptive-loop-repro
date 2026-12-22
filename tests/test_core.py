"""Unit, regression, and independent hand-calculated verification tests for reproduce.core."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from reproduce.core import (
    OnlineQuota,
    aggregate_mixed_depth,
    assign_quota,
    compute_2x2_interaction,
    compute_interaction_from_marginals,
    joint_oracle_dp,
    paired_bootstrap,
    parse_l3_stats_txt,
    spearman_rank_corr,
)
from reproduce.pipeline import run_reproduction


# ---------------------------------------------------------------------------
# 1. Independent hand-calculated 2x2 factorial interaction tests
# ---------------------------------------------------------------------------
def test_2x2_interaction_hand_calculated_negative_i():
    # L00=3.00 (low,2), L10=2.90 (high,2), L01=2.70 (low,3), L11=2.65 (high,3)
    # D_low = 0.30, D_high = 0.25, M_2 = 0.10, M_3 = 0.05
    # I = D_high - D_low = -0.05 = M_3 - M_2; -I = +0.05; gap_shrink = 50%
    res = compute_2x2_interaction(3.00, 2.90, 2.70, 2.65)
    assert math.isclose(res["D_low"], 0.30, abs_tol=1e-12)
    assert math.isclose(res["D_high"], 0.25, abs_tol=1e-12)
    assert math.isclose(res["M_2"], 0.10, abs_tol=1e-12)
    assert math.isclose(res["M_3"], 0.05, abs_tol=1e-12)
    assert math.isclose(res["I"], -0.05, abs_tol=1e-12)
    assert math.isclose(res["neg_I"], 0.05, abs_tol=1e-12)
    assert math.isclose(res["gap_shrink_pct"], 50.0, abs_tol=1e-12)
    # Negative I means 3rd-round benefit is larger at low KV (partial substitutability)
    assert res["I"] < 0 and res["D_low"] > res["D_high"]


def test_2x2_sign_flip_and_axis_swap_regression():
    # Sign flip: if someone reports +I instead of -I, identity check must reject it
    with pytest.raises(ValueError, match="disagrees"):
        compute_interaction_from_marginals(
            d_low=0.2044727, d_high=0.1931229, m2=0.0461985, m3=0.0348487, reported_i=+0.0113498
        )
    # Axis swap: swapping (L10, L01) swaps M and D while keeping I=L10+L01-L00-L11;
    # passing swapped marginals into reported_i check or checking D vs M catches axis confusion
    normal = compute_2x2_interaction(3.00, 2.90, 2.70, 2.65)
    swapped = compute_2x2_interaction(3.00, 2.70, 2.90, 2.65)
    assert math.isclose(normal["M_2"], 0.10, abs_tol=1e-12)
    assert math.isclose(swapped["M_2"], 0.30, abs_tol=1e-12)
    assert not math.isclose(normal["gap_shrink_pct"], swapped["gap_shrink_pct"], abs_tol=1e-3)


def test_2x2_wrong_retention_rates_rejected():
    # High retention is 37.5%, NOT 100%
    with pytest.raises(ValueError, match="Invalid KV retention pair"):
        compute_2x2_interaction(3.0, 2.9, 2.7, 2.65, low_rate=25.0, high_rate=100.0)
    with pytest.raises(ValueError, match="Invalid KV retention pair"):
        compute_2x2_interaction(3.0, 2.9, 2.7, 2.65, low_rate=12.5, high_rate=37.5)


def test_2x2_m2_zero_and_nan_rejected():
    # M_2 == 0 (L00 == L10) -> division by zero in gap_shrink_pct must be rejected
    with pytest.raises(ValueError, match="M_2 must be strictly positive"):
        compute_2x2_interaction(3.0, 3.0, 2.7, 2.65)
    # NaN / Inf rejected
    with pytest.raises(ValueError, match="finite"):
        compute_2x2_interaction(float("nan"), 2.9, 2.7, 2.65)
    with pytest.raises(ValueError, match="finite"):
        compute_2x2_interaction(3.0, float("inf"), 2.7, 2.65)


# ---------------------------------------------------------------------------
# 2. stats.txt strict parser negative tests (missing Arm, duplicate, identity)
# ---------------------------------------------------------------------------
def test_parse_l3_stats_txt_missing_arm_and_duplicate_rejected():
    valid_arm3 = (
        "3 global Dlow,Dhigh,M2,M3,I 0.2044727 0.1931229 0.0461985 0.0348487 -0.0113498\n"
        "3 25.0 curve NLL P3 P4 random native [2.72761 2.727488 2.764207 2.739289] "
        "gain P3/random P3/native P4/P3 [0.036597 0.011679 0.000122] "
        "CI [[0.034131, 0.009319, -0.000197], [0.038977, 0.013788, 0.000438]]\n"
    )
    # Missing Arm 5
    with pytest.raises(ValueError, match="Missing required Arm 5"):
        parse_l3_stats_txt(valid_arm3)
    # Duplicate Arm 3
    with pytest.raises(ValueError, match="Duplicate global line for Arm 3"):
        parse_l3_stats_txt(valid_arm3 + valid_arm3)


# ---------------------------------------------------------------------------
# 3. Bootstrap denominator / NaN & hand-calculated tests
# ---------------------------------------------------------------------------
def test_paired_bootstrap_insufficient_denominator_and_nan():
    with pytest.raises(ValueError, match="Insufficient series count"):
        paired_bootstrap([0.1, 0.2, 0.3], ["a", "a", "b"])
    with pytest.raises(ValueError, match="Non-finite"):
        paired_bootstrap([0.1, float("nan"), 0.2, 0.3], ["a", "a", "b", "b"])


def test_paired_bootstrap_hand_calculated_uniform_strata():
    # Stratum a mean = 1.0, stratum b mean = 3.0 -> uniform stratum mean = 2.0
    res = paired_bootstrap([1.0, 1.0, 3.0, 3.0, 3.0], ["a", "a", "b", "b", "b"], reps=200, seed=174)
    assert math.isclose(res["mean"], 2.0, abs_tol=1e-12)
    assert res["ci95"] == [2.0, 2.0]


# ---------------------------------------------------------------------------
# 4. Joint Oracle DP & OnlineQuota hand-calculated tests
# ---------------------------------------------------------------------------
def test_joint_oracle_dp_hand_calculated():
    # N=1, B=4 -> quota k=1 high-KV slot and k=1 depth-3 slot.
    # Token 0: high-KV saves 0.5 (L00=2.0, L10=1.5, L01=2.0, L11=1.5)
    # Token 1: depth-3 saves 0.6 (L00=2.0, L10=2.0, L01=1.4, L11=1.4)
    # Token 2,3: neutral (2.0 everywhere)
    # Optimal: pick (m=1,d=0) at tok 0 and (m=0,d=1) at tok 1 -> sum = 1.5+1.4+2.0+2.0 = 6.9 -> mean = 1.725
    cells = np.array([[
        [2.0, 1.5, 2.0, 1.5],
        [2.0, 2.0, 1.4, 1.4],
        [2.0, 2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0, 2.0],
    ]], dtype=np.float64)
    opt = joint_oracle_dp(cells)
    assert math.isclose(float(opt[0]), 1.725, abs_tol=1e-12)


def test_online_quota_exact_1_of_4_and_causal():
    scores = [0.1, 0.9, 0.8, 0.2, 0.1, 0.2, 0.3, 0.4]
    mask = assign_quota(scores, [(0, 8)], tau=[0.5, 0.5, 0.5])
    # Block 0: tok 1 (>0.5) picked; Block 1: none >0.5 so forced pick at j=3 (tok 7)
    assert mask.tolist() == [False, True, False, False, False, False, False, True]
    assert int(mask.sum()) == 2
    # Causality check: changing future scores after tok 1 does NOT affect mask[0:2]
    scores_alt = [0.1, 0.9, 99.0, 99.0, 0.1, 0.2, 0.3, 0.4]
    mask_alt = assign_quota(scores_alt, [(0, 8)], tau=[0.5, 0.5, 0.5])
    assert mask_alt[:2].tolist() == mask[:2].tolist()


def test_spearman_rank_corr_hand_calculated():
    assert math.isclose(spearman_rank_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, abs_tol=1e-12)
    assert math.isclose(spearman_rank_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, abs_tol=1e-12)
    assert spearman_rank_corr([1, 1, 1], [1, 2, 3]) is None


# ---------------------------------------------------------------------------
# 5. End-to-end bundled data reproduction test
# ---------------------------------------------------------------------------
def test_end_to_end_reproduction(tmp_path: Path):
    report = run_reproduction(out_dir=tmp_path, make_tables=True, make_figures=True, verify=True)
    assert report["status"] == "PASS"
    assert report["checks_passed"] == report["checks_total"]
    assert report["checks_total"] >= 100
    assert report["max_abs_diff"] < 1e-6
    for fname in (
        "tables/l3_interaction_recomputed.csv",
        "tables/mixed_depth_2x2_recomputed.csv",
        "tables/granularity_recomputed.csv",
        "tables/rotate_recomputed.csv",
        "tables/memory_only_summary.csv",
        "figures/fig2_memory_and_g1_contrasts.svg",
        "figures/fig2_memory_and_g1_contrasts.png",
        "figures/fig3_mixed_depth_and_reversal.svg",
        "figures/fig3_mixed_depth_and_reversal.png",
        "figures/fig4_block_granularity.svg",
        "figures/fig4_block_granularity.png",
    ):
        p = tmp_path / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing output {fname}"
