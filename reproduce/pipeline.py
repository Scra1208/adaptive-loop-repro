"""End-to-end CPU reproduction pipeline for the minimal public package."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from reproduce.core import (
    aggregate_granularity,
    aggregate_mixed_depth,
    aggregate_rotate,
    parse_l3_stats_txt,
)
from reproduce.figures import generate_all_figures

PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PKG_ROOT / "data"
DEFAULT_OUT_DIR = PKG_ROOT / "outputs"


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fmt(val: float | None) -> str:
    if val is None:
        return ""
    return f"{float(val):.9f}"


def run_reproduction(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    make_tables: bool = True,
    make_figures: bool = True,
    verify: bool = True,
) -> Dict[str, object]:
    """Recompute all tables and figures from bundled sanitized primary data."""
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    checks: List[Dict[str, object]] = []

    def record_check(name: str, expected: float, actual: float, tol: float) -> None:
        diff = abs(actual - expected)
        ok = diff <= tol
        checks.append({
            "check": name,
            "expected": expected,
            "actual": actual,
            "abs_diff": diff,
            "tol": tol,
            "passed": ok,
        })
        if verify and not ok:
            raise AssertionError(f"Verification failed for {name}: expected={expected}, actual={actual}, diff={diff} > {tol}")

    # 1. L3 2x2 global interaction from primary_l3_stats.txt (pre-aggregated marginals)
    l3_globals, l3_p4_p3 = parse_l3_stats_txt((data_dir / "primary_l3_stats.txt").read_text(encoding="utf-8"))
    record_check("L3_Arm3_I", -0.0113498, l3_globals["3"]["I"], 2e-7)
    record_check("L3_Arm5_I", -0.0102168, l3_globals["5"]["I"], 2e-7)
    record_check("L3_Arm3_gap_shrink_pct", 24.5674643, l3_globals["3"]["gap_shrink_pct"], 5e-3)
    record_check("L3_Arm5_gap_shrink_pct", 22.9391188, l3_globals["5"]["gap_shrink_pct"], 5e-3)

    l3_rows = []
    for arm, cell in (("3", "3-2048"), ("5", "5-2048")):
        g = l3_globals[arm]
        l3_rows.append({
            "arm": cell,
            "low_retention_pct": "25.0",
            "high_retention_pct": "37.5",
            "D_low": _fmt(g["D_low"]),
            "D_high": _fmt(g["D_high"]),
            "M_2": _fmt(g["M_2"]),
            "M_3": _fmt(g["M_3"]),
            "I_Dhigh_minus_Dlow": _fmt(g["I"]),
            "neg_I_extra_gain_at_low": _fmt(g["neg_I"]),
            "gap_shrink_pct": _fmt(g["gap_shrink_pct"]),
            "reproduction_tier": "recomputed_from_preaggregated_marginals",
        })

    # 2. Mixed-depth 2x2 decomposition (full 128-series recomputation)
    mix_raw = json.loads((data_dir / "primary_mix_results.json").read_text(encoding="utf-8"))
    mix_recomputed: Dict[str, Dict[str, object]] = {}
    mix_rows = []
    for rate in ("25.0", "37.5"):
        sub = mix_raw["data"][rate]
        re_res = aggregate_mixed_depth(sub["rows"])
        mix_recomputed[rate] = re_res
        for comp in ("total", "core", "coda", "interaction", "sampling", "block_gain", "block_vs_f2"):
            ref = sub["results"][comp]
            cur = re_res[comp]
            record_check(f"Mix_{rate}_{comp}_mean", float(ref["mean"]), float(cur["mean"]), 1e-12)
            record_check(f"Mix_{rate}_{comp}_ci_lo", float(ref["ci95"][0]), float(cur["ci95"][0]), 1e-12)
            record_check(f"Mix_{rate}_{comp}_ci_hi", float(ref["ci95"][1]), float(cur["ci95"][1]), 1e-12)
            mix_rows.append({
                "rate": rate,
                "component": comp,
                "mean": _fmt(cur["mean"]),
                "ci_low": _fmt(cur["ci95"][0]),
                "ci_high": _fmt(cur["ci95"][1]),
                "p_centered": _fmt(cur["p_centered"]),
                "n_series": cur["n"],
                "reproduction_tier": "recomputed_from_128_series_4cell",
            })

    # 3. Granularity & Pure-history / Oracle diagnostics (full 128-series recomputation)
    gran_raw = json.loads((data_dir / "primary_mix_granularity.json").read_text(encoding="utf-8"))
    gran_recomputed: Dict[str, Dict[str, object]] = {}
    gran_rows = []
    for rate in ("25.0", "37.5"):
        sub = gran_raw["data"][rate]
        re_g = aggregate_granularity(sub["rows"])
        gran_recomputed[rate] = re_g
        for mode in ("random", "A8", "A8_ideal", "8", "32", "128", "oracle", "oracle_ideal"):
            ref_g = sub["gains"][mode]
            cur_g = re_g["gains"][mode]
            record_check(f"Gran_{rate}_{mode}_mean", float(ref_g["mean"]), float(cur_g["mean"]), 1e-12)
            record_check(f"Gran_{rate}_{mode}_ci_lo", float(ref_g["ci95"][0]), float(cur_g["ci95"][0]), 1e-12)
            record_check(f"Gran_{rate}_{mode}_ci_hi", float(ref_g["ci95"][1]), float(cur_g["ci95"][1]), 1e-12)
            gran_rows.append({
                "rate": rate,
                "mode": mode,
                "diagnostic_only": str(mode in ("A8_ideal", "oracle", "oracle_ideal")),
                "gain_vs_f2": _fmt(cur_g["mean"]),
                "ci_low": _fmt(cur_g["ci95"][0]),
                "ci_high": _fmt(cur_g["ci95"][1]),
                "nll_mean": _fmt(re_g["means"][mode]),
                "reproduction_tier": "recomputed_from_128_series",
            })

    # 4. Balanced 4-phase block rotation (full 128-series recomputation)
    rot_raw = json.loads((data_dir / "primary_mix_rotate.json").read_text(encoding="utf-8"))
    rot_recomputed: Dict[str, Dict[str, object]] = {}
    rot_rows = []
    for rate in ("25.0", "37.5"):
        sub = rot_raw["data"][rate]
        re_r = aggregate_rotate(sub["rows"])
        rot_recomputed[rate] = re_r
        for key in ("loss_1", "loss_32", "loss_128", "delta128", "gain128"):
            ref_r = sub["results"][key]
            cur_r = re_r[key]
            record_check(f"Rotate_{rate}_{key}_mean", float(ref_r["mean"]), float(cur_r["mean"]), 1e-12)
            record_check(f"Rotate_{rate}_{key}_ci_lo", float(ref_r["ci95"][0]), float(cur_r["ci95"][0]), 1e-12)
            record_check(f"Rotate_{rate}_{key}_ci_hi", float(ref_r["ci95"][1]), float(cur_r["ci95"][1]), 1e-12)
        for blk_sz, key, rel_red in (
            (1, "loss_1", 0.0),
            (32, "loss_32", re_r["rel_reduction_32_vs_1"]),
            (128, "loss_128", re_r["rel_reduction_128_vs_1"]),
        ):
            cur_r = re_r[key]
            rot_rows.append({
                "rate": rate,
                "block_size": blk_sz,
                "metric": "excess_loss",
                "mean": _fmt(cur_r["mean"]),
                "ci_low": _fmt(cur_r["ci95"][0]),
                "ci_high": _fmt(cur_r["ci95"][1]),
                "rel_reduction_vs_B1": _fmt(rel_red),
                "reproduction_tier": "recomputed_from_128_series",
            })

    # 5. Memory-only & Recent-exception (reported summary JSON redraw)
    mem_raw = json.loads((data_dir / "primary_memory_results.json").read_text(encoding="utf-8"))
    res_raw = json.loads((data_dir / "primary_memory_residency.json").read_text(encoding="utf-8"))
    exc_raw = json.loads((data_dir / "primary_recent_exception.json").read_text(encoding="utf-8"))
    mem_by_cell = {r["cell"]: r for r in mem_raw["results"]}
    exc_by_cell = {r["cell"]: r for r in exc_raw}
    memory_summary = {}
    mem_rows = []
    for cell, model_pol in (("5-2048", "joint"), ("3-2048", "robust")):
        mr = mem_by_cell[cell]
        er = exc_by_cell[cell]
        nlls = res_raw[cell]["nll"]
        memory_summary[cell] = {
            "primary_mean": float(mr["primary"]["mean"]),
            "primary_ci": [float(mr["primary"]["ci95"][0]), float(mr["primary"]["ci95"][1])],
            "exception_mean": float(er["gains"]["recent"]["mean"]),
            "exception_ci": [float(er["gains"]["recent"]["ci95"][0]), float(er["gains"]["recent"]["ci95"][1])],
            "recent_nll": float(nlls["recent"]),
            "model_nll": float(nlls[model_pol]),
        }
        # Cross-check recent - model consistency
        record_check(f"Mem_{cell}_recent_minus_model", float(mr["primary"]["mean"]), float(nlls["recent"] - nlls[model_pol]), 1e-12)
        for pol in ("high", "recent", "layer2", "low", "random", model_pol):
            mem_rows.append({
                "arm": cell,
                "policy": "model" if pol == model_pol else pol,
                "raw_policy": pol,
                "nll_bf16": _fmt(nlls[pol]),
                "delta_vs_low": _fmt(nlls["low"] - nlls[pol]),
                "reproduction_tier": "reported_summary_redraw",
            })

    # 6. G1 contrasts summary (reported summary CSV redraw)
    g1_contrasts_25: Dict[str, Dict[str, float]] = {}
    with (data_dir / "g1_contrasts_summary.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["rate"] == "25.0":
                g1_contrasts_25[row["contrast"]] = {
                    "mean": float(row["mean"]),
                    "ci_low": float(row["ci_low"]),
                    "ci_high": float(row["ci_high"]),
                }

    if make_tables:
        _write_csv(tables_dir / "l3_interaction_recomputed.csv", l3_rows)
        _write_csv(tables_dir / "mixed_depth_2x2_recomputed.csv", mix_rows)
        _write_csv(tables_dir / "granularity_recomputed.csv", gran_rows)
        _write_csv(tables_dir / "rotate_recomputed.csv", rot_rows)
        _write_csv(tables_dir / "memory_only_summary.csv", mem_rows)

    summary = {
        "l3_interaction": l3_globals,
        "l3_p4_p3_25": l3_p4_p3,
        "mixed_depth": mix_recomputed,
        "granularity": gran_recomputed,
        "rotate": rot_recomputed,
        "memory_only": memory_summary,
        "g1_contrasts_25": g1_contrasts_25,
    }

    figures_meta = {}
    if make_figures:
        figures_meta = generate_all_figures(summary, figures_dir)

    report = {
        "status": "PASS",
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "max_abs_diff": max((c["abs_diff"] for c in checks), default=0.0),
        "figures_generated": figures_meta,
        "reproduction_tiers": {
            "mixed_depth_2x2 (Fig 3)": "recomputed_from_128_series_4cell",
            "granularity_and_diag (Fig 3/4)": "recomputed_from_128_series",
            "rotate_4phase (Fig 4)": "recomputed_from_128_series",
            "l3_interaction (Table/Fig)": "recomputed_from_preaggregated_marginals",
            "memory_only_and_recent_exc (Fig 2)": "reported_summary_redraw",
            "g1_compact_contrasts (Fig 2/Table 2)": "reported_summary_redraw",
            "joint_oracle_dp_and_quota (unit tests)": "synthetic_pure_function_verification",
        },
        "checks": checks,
    }
    (out_dir / "reproduction_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
