"""Pure-function statistical and algorithmic core for CPU reproducibility.

Conventions (fixed across the study):
- Low KV retention = 25.0%, High KV retention = 37.5% (NOT 100%).
- Factorial cell indices are ordered (memory, depth):
    L00 = low-KV, 2-round NLL
    L10 = high-KV, 2-round NLL
    L01 = low-KV, 3-round NLL
    L11 = high-KV, 3-round NLL
- Marginal gains:
    D_low  = L00 - L01   (3rd-round gain at low KV, positive = 3rd round better)
    D_high = L10 - L11   (3rd-round gain at high KV, positive = 3rd round better)
    M_2    = L00 - L10   (high-KV gain at 2 rounds, positive = high KV better)
    M_3    = L01 - L11   (high-KV gain at 3 rounds, positive = high KV better)
- Interaction:
    I = D_high - D_low = M_3 - M_2
    Negative I means the 3rd-round gain is larger at low KV (partial substitutability).
    Extra 3rd-round gain at low KV is -I = D_low - D_high = M_2 - M_3.
    Relative KV-gap shrinkage (%) = 100 * (M_2 - M_3) / M_2
    (applies ONLY to the NLL gap between retention rates, NOT total NLL/memory/latency).
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

EXPECTED_LOW_RATE = 25.0
EXPECTED_HIGH_RATE = 37.5
EXPECTED_N_SERIES = 128
EXPECTED_STRATA = 4
EXPECTED_PER_STRATUM = 32


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def validate_rates(low_rate: float, high_rate: float) -> None:
    """Enforce the study's exact 25.0% vs 37.5% KV retention definition."""
    _require(
        math.isfinite(low_rate) and math.isfinite(high_rate),
        "Retention rates must be finite.",
    )
    _require(
        abs(low_rate - EXPECTED_LOW_RATE) <= 1e-9 and abs(high_rate - EXPECTED_HIGH_RATE) <= 1e-9,
        f"Invalid KV retention pair ({low_rate}, {high_rate}); expected ({EXPECTED_LOW_RATE}, {EXPECTED_HIGH_RATE}).",
    )


def compute_2x2_interaction(
    l00: float,
    l10: float,
    l01: float,
    l11: float,
    *,
    low_rate: float = EXPECTED_LOW_RATE,
    high_rate: float = EXPECTED_HIGH_RATE,
) -> Dict[str, float]:
    """Compute 2x2 factorial marginal gains and interaction from (L00, L10, L01, L11).

    Raises ValueError on non-finite inputs, invalid retention rates, or M_2 <= 0.
    """
    validate_rates(low_rate, high_rate)
    vals = [l00, l10, l01, l11]
    _require(all(isinstance(v, (int, float, np.floating)) and math.isfinite(float(v)) for v in vals),
             "All 4-cell NLL values must be finite.")
    l00, l10, l01, l11 = map(float, vals)

    d_low = l00 - l01
    d_high = l10 - l11
    m2 = l00 - l10
    m3 = l01 - l11
    inter_d = d_high - d_low
    inter_m = m3 - m2
    _require(abs(inter_d - inter_m) <= 1e-12, f"Algebraic identity failed: {inter_d} vs {inter_m}")
    _require(m2 > 0.0, f"M_2 must be strictly positive to compute relative gap shrinkage; got {m2}")

    gap_shrink_pct = 100.0 * (m2 - m3) / m2
    return {
        "L00": l00,
        "L10": l10,
        "L01": l01,
        "L11": l11,
        "D_low": d_low,
        "D_high": d_high,
        "M_2": m2,
        "M_3": m3,
        "I": inter_d,
        "neg_I": -inter_d,
        "gap_shrink_pct": gap_shrink_pct,
    }


def compute_interaction_from_marginals(
    d_low: float,
    d_high: float,
    m2: float,
    m3: float,
    reported_i: float | None = None,
    *,
    low_rate: float = EXPECTED_LOW_RATE,
    high_rate: float = EXPECTED_HIGH_RATE,
    tol: float = 2e-7,
) -> Dict[str, float]:
    """Validate and compute interaction metrics from pre-aggregated marginals (D_low, D_high, M_2, M_3).

    Used when only the marginal summary table (not raw 4-cell absolute NLLs) is available.
    """
    validate_rates(low_rate, high_rate)
    vals = [d_low, d_high, m2, m3]
    if reported_i is not None:
        vals.append(reported_i)
    _require(all(math.isfinite(float(v)) for v in vals), "Marginal inputs must be finite.")
    d_low, d_high, m2, m3 = float(d_low), float(d_high), float(m2), float(m3)
    _require(m2 > 0.0, f"M_2 must be strictly positive; got {m2}")

    i_from_d = d_high - d_low
    i_from_m = m3 - m2
    _require(
        abs(i_from_d - i_from_m) <= tol,
        f"Two-identity mismatch: D_high-D_low={i_from_d:.9f} vs M_3-M_2={i_from_m:.9f} (tol={tol})",
    )
    inter = float(reported_i) if reported_i is not None else i_from_d
    if reported_i is not None:
        _require(
            abs(i_from_d - inter) <= tol and abs(i_from_m - inter) <= tol,
            f"Reported I={inter:.9f} disagrees with D_high-D_low={i_from_d:.9f} / M_3-M_2={i_from_m:.9f}",
        )
    return {
        "D_low": d_low,
        "D_high": d_high,
        "M_2": m2,
        "M_3": m3,
        "I": inter,
        "neg_I": -inter,
        "gap_shrink_pct": 100.0 * (m2 - m3) / m2,
    }


def parse_l3_stats_txt(text: str, tol: float = 2e-7) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Strictly parse L3_REVIEW_2K_1221/stats.txt global interaction and 25.0% P4/P3 lines.

    Rejects duplicate arms, missing Arm 3 or Arm 5, non-finite values, or identity violations.
    """
    re_glob = re.compile(
        r"^([35])\s+global\s+Dlow,Dhigh,M2,M3,I\s+"
        r"([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$"
    )
    re_curve = re.compile(
        r"^([35])\s+25\.0\s+curve\s+NLL\s+P3\s+P4\s+random\s+native\s+\[.*?\]\s+"
        r"gain\s+P3/random\s+P3/native\s+P4/P3\s+\[\s*([^\]]+)\]\s+CI\s+\[\[(.*?)\],\s*\[(.*?)\]\]\s*$"
    )
    globals_parsed: Dict[str, Dict[str, float]] = {}
    p4_p3_25: Dict[str, Dict[str, float]] = {}

    for line in text.splitlines():
        s = line.strip()
        m = re_glob.match(s)
        if m:
            arm = m.group(1)
            _require(arm not in globals_parsed, f"Duplicate global line for Arm {arm}")
            dlow, dhigh, m2, m3, inter = [float(m.group(i)) for i in range(2, 7)]
            globals_parsed[arm] = compute_interaction_from_marginals(
                dlow, dhigh, m2, m3, reported_i=inter, tol=tol
            )
        mc = re_curve.match(s)
        if mc:
            arm = mc.group(1)
            _require(arm not in p4_p3_25, f"Duplicate 25.0 curve line for Arm {arm}")
            gains = [float(x) for x in mc.group(2).split()]
            ci_lo = [float(x.strip()) for x in mc.group(3).split(",")]
            ci_hi = [float(x.strip()) for x in mc.group(4).split(",")]
            _require(len(gains) == 3 and len(ci_lo) == 3 and len(ci_hi) == 3, f"Bad curve tuple for Arm {arm}")
            vals = [gains[2], ci_lo[2], ci_hi[2]]
            _require(all(math.isfinite(v) for v in vals), f"Non-finite P4/P3 values for Arm {arm}")
            p4_p3_25[arm] = {"mean": gains[2], "ci_low": ci_lo[2], "ci_high": ci_hi[2]}

    for arm in ("3", "5"):
        _require(arm in globals_parsed, f"Missing required Arm {arm} global interaction line")
        _require(arm in p4_p3_25, f"Missing required Arm {arm} 25.0% P4/P3 curve line")
    return globals_parsed, p4_p3_25


def paired_bootstrap(
    values: Sequence[float] | np.ndarray,
    sources: Sequence[str] | np.ndarray,
    *,
    reps: int = 4000,
    seed: int = 174,
) -> Dict[str, object]:
    """Within-source paired bootstrap with uniform stratum weights.

    Exact pure-NumPy match to C60_POST_V1/stats.py:effect().
    """
    v = np.asarray(values, dtype=np.float64)
    src = np.asarray(sources)
    _require(v.ndim == 1 and len(src) == len(v) and len(v) > 0, "Invalid contrast array or length mismatch.")
    _require(bool(np.isfinite(v).all()), "Non-finite values detected in contrast array.")
    _require(reps >= 1, "Bootstrap reps must be >= 1.")

    rng = np.random.default_rng(seed)
    means: Dict[str, float] = {}
    boot = np.zeros(reps, dtype=np.float64)
    uniq = np.unique(src)
    _require(len(uniq) >= 1, "No source strata provided.")

    for k in uniq:
        a = v[src == k]
        _require(len(a) >= 2, f"Insufficient series count in stratum {k}: need >= 2, got {len(a)}")
        boot = boot + rng.choice(a, (reps, len(a))).mean(axis=1)
        means[str(k)] = float(a.mean())

    d = float(np.mean(list(means.values())))
    boot = boot / len(means)
    ci95 = np.quantile(boot, [0.025, 0.975]).tolist()
    p_centered = float((1 + np.sum(np.abs(boot - d) >= abs(d))) / (reps + 1))
    return {
        "mean": d,
        "ci95": [float(ci95[0]), float(ci95[1])],
        "by_source": means,
        "p_centered": p_centered,
        "n": int(len(v)),
    }


def validate_series_rows(rows: Sequence[Mapping[str, object]], label: str, expected_n: int = EXPECTED_N_SERIES) -> None:
    """Validate 128-series balanced 4x32 cohort with unique series IDs."""
    _require(len(rows) == expected_n, f"{label}: expected {expected_n} rows, got {len(rows)}")
    sids = [r.get("series_id") for r in rows]
    _require(all(s is not None for s in sids), f"{label}: missing series_id")
    _require(len(set(sids)) == expected_n, f"{label}: duplicate series_id detected")
    srcs = [str(r.get("src", "")) for r in rows]
    counts = {k: srcs.count(k) for k in sorted(set(srcs))}
    _require(
        len(counts) == EXPECTED_STRATA and all(c == EXPECTED_PER_STRATUM for c in counts.values()),
        f"{label}: unbalanced strata {counts}",
    )


def aggregate_mixed_depth(rows: Sequence[Mapping[str, object]], reps: int = 4000, seed: int = 174) -> Dict[str, Dict[str, object]]:
    """Recompute the 2x2 Core x Coda mixed-depth intervention table from per-series rows."""
    validate_series_rows(rows, "mixed_depth")
    src = np.array([str(r["src"]) for r in rows])
    a = np.array([float(r["mixed"]) for r in rows], dtype=np.float64)
    b = np.array([float(r["pure_core"]) for r in rows], dtype=np.float64)
    d = np.array([float(r["split_coda"]) for r in rows], dtype=np.float64)
    e = np.array([float(r["pure"]) for r in rows], dtype=np.float64)
    f = np.array([float(r["block16"]) for r in rows], dtype=np.float64)
    g = np.array([float(r["f2"]) for r in rows], dtype=np.float64)
    h = np.array([float(r["f3"]) for r in rows], dtype=np.float64)

    contrasts = {
        "total": a - e,
        "core": a - b,
        "coda": a - d,
        "interaction": a - b - d + e,
        "block_gain": a - f,
        "block_vs_f2": g - f,
        "sampling": e - (0.75 * g + 0.25 * h),
    }
    return {k: paired_bootstrap(x, src, reps=reps, seed=seed) for k, x in contrasts.items()}


def aggregate_rotate(rows: Sequence[Mapping[str, object]], reps: int = 4000, seed: int = 174) -> Dict[str, Dict[str, object]]:
    """Recompute 4-phase balanced block-rotation excess loss from per-series rows."""
    validate_series_rows(rows, "rotate")
    src = np.array([str(r["src"]) for r in rows])
    f2 = np.array([float(r["f2"]) for r in rows], dtype=np.float64)
    f3 = np.array([float(r["f3"]) for r in rows], dtype=np.float64)
    x1 = np.array([float(r["1"]) for r in rows], dtype=np.float64)
    x32 = np.array([float(r["32"]) for r in rows], dtype=np.float64)
    x128 = np.array([float(r["128"]) for r in rows], dtype=np.float64)
    base_mix = 0.75 * f2 + 0.25 * f3

    out = {
        "loss_1": paired_bootstrap(x1 - base_mix, src, reps=reps, seed=seed),
        "loss_32": paired_bootstrap(x32 - base_mix, src, reps=reps, seed=seed),
        "loss_128": paired_bootstrap(x128 - base_mix, src, reps=reps, seed=seed),
        "gain128": paired_bootstrap(f2 - x128, src, reps=reps, seed=seed),
        "delta128": paired_bootstrap(x1 - x128, src, reps=reps, seed=seed),
    }
    l1 = float(out["loss_1"]["mean"])
    _require(l1 > 0.0, f"loss_1 must be positive to compute relative excess-loss reduction; got {l1}")
    out["rel_reduction_32_vs_1"] = (l1 - float(out["loss_32"]["mean"])) / l1
    out["rel_reduction_128_vs_1"] = (l1 - float(out["loss_128"]["mean"])) / l1
    return out


def aggregate_granularity(rows: Sequence[Mapping[str, object]], reps: int = 4000, seed: int = 174) -> Dict[str, object]:
    """Recompute granularity & pure-history / Oracle gains vs fixed2 from per-series rows."""
    validate_series_rows(rows, "granularity")
    src = np.array([str(r["src"]) for r in rows])
    f2 = np.array([float(r["f2"]) for r in rows], dtype=np.float64)
    modes = ("A8", "random", "8", "32", "128", "oracle", "oracle_ideal", "A8_ideal")
    gains = {}
    means = {}
    for k in rows[0]:
        if k in ("series_id", "src"):
            continue
        arr = np.array([float(r[k]) for r in rows], dtype=np.float64)
        _require(bool(np.isfinite(arr).all()), f"Non-finite values in granularity column {k}")
        means[k] = float(arr.mean())
    for m in modes:
        arr = np.array([float(r[m]) for r in rows], dtype=np.float64)
        gains[m] = paired_bootstrap(f2 - arr, src, reps=reps, seed=seed)
    return {"means": means, "gains": gains}


def joint_oracle_dp(cells_4: np.ndarray) -> np.ndarray:
    """Exact DP for an additive frozen 4-cell table with equal 25% quotas (k = B // 4).

    Pure-NumPy port of C60_POST_V1/stats.py:joint_oracle().
    cells_4 has shape (N, B, 4) with last axis [L00, L10, L01, L11].
    """
    l = np.asarray(cells_4, dtype=np.float64)
    _require(l.ndim == 3 and l.shape[2] == 4, "cells_4 must have shape (N, B, 4).")
    _require(bool(np.isfinite(l).all()), "cells_4 must be finite.")
    n, b, _ = l.shape
    k = b // 4
    _require(k >= 1, f"Sequence length B={b} too small for 25% oracle budget (need B >= 4).")
    dp = np.full((n, k + 1, k + 1), np.inf, dtype=np.float64)
    dp[:, 0, 0] = 0.0
    for j in range(b):
        nxt = dp + l[:, j, 0, None, None]
        for m_inc, d_inc, idx in ((1, 0, 1), (0, 1, 2), (1, 1, 3)):
            np.minimum(
                nxt[:, m_inc:, d_inc:],
                dp[:, : k + 1 - m_inc, : k + 1 - d_inc] + l[:, j, idx, None, None],
                out=nxt[:, m_inc:, d_inc:],
            )
        dp = nxt
    return dp[:, k, k] / b


class OnlineQuota:
    """Causal 1-of-4 quota allocator (pure-Python port of PI_PAIR_GAIN/budget.py:Quota).

    Guarantees exactly 1 selected token per complete 4-token block (mean depth = 2.25)
    without lookahead or document-end knowledge.
    """

    def __init__(self, tau: Sequence[float]):
        arr = np.asarray(tau, dtype=np.float64)
        _require(arr.shape == (3,) and bool(np.isfinite(arr).all()), "tau must be 3 finite thresholds.")
        self.th = arr.tolist()
        self.i = 0
        self.used = False

    def step(self, z: float) -> bool:
        _require(math.isfinite(float(z)), "Score z must be finite.")
        j = self.i % 4
        if j == 0:
            self.used = False
        take = (not self.used) and (j == 3 or float(z) > self.th[j])
        self.used = self.used or take
        self.i += 1
        return take


def assign_quota(scores: Sequence[float] | np.ndarray, spans: Sequence[Tuple[int, int]], tau: Sequence[float]) -> np.ndarray:
    """Apply OnlineQuota independently per document span."""
    z = np.asarray(scores, dtype=np.float64)
    _require(z.ndim == 1 and len(spans) > 0 and len(z) == spans[-1][1], "Invalid scores or spans.")
    _require(bool(np.isfinite(z).all()), "Scores must be finite.")
    mask = np.zeros(len(z), dtype=bool)
    for lo, end in spans:
        q = OnlineQuota(tau)
        for idx in range(lo, end):
            mask[idx] = q.step(float(z[idx]))
    return mask


def spearman_rank_corr(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float | None:
    """Tie-aware Spearman rank correlation (matches C60_POST_V1/stats.py:spearman)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    _require(xa.shape == xb.shape and xa.ndim == 1 and len(xa) >= 2, "Inputs must be 1D arrays of equal length >= 2.")
    _require(bool(np.isfinite(xa).all() and np.isfinite(xb).all()), "Inputs must be finite.")
    if np.ptp(xa) == 0.0 or np.ptp(xb) == 0.0:
        return None

    def _ranks(x: np.ndarray) -> np.ndarray:
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        return (np.cumsum(cnt) - 0.5 * cnt)[inv]

    return float(np.corrcoef(_ranks(xa), _ranks(xb))[0, 1])
