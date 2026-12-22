# Adaptive Memory and Compute Allocation in Looped Transformers — Minimal CPU Reproducibility Package

This repository is an independent, CPU-only minimal reproducibility package for the exploratory technical report:

> **An Empirical Study of Adaptive Memory and Compute Allocation in Looped Transformers: KV Compression, Loop Count, and Mixed-Depth Execution**

## Scope & Limitations

- **What this package reproduces (CPU-only, offline)**: Recomputes primary effect sizes, 95% paired within-source bootstrap confidence intervals (`reps=4000`, `seed=174`), algebraic interaction identities, and verification figures from sanitized 2K dev-audit numerical outputs.
- **What this package does NOT do**: It does **not** perform model training, GPU inference, checkpoint loading, or full end-to-end experimental replication from raw corpora. Model weights, training corpora, sealed `select`/`Test` splits, and internal automation infrastructure are intentionally excluded.
- **Experimental scope**: Frozen 60M-class looped Transformer (48,259,649 unique parameters with tied embeddings), 2K context, 4 sources × 32 series = 128 dev-audit series, single training seed. All conclusions are restricted to this evaluated setting.

## Verified Environment

- **Verified OS / Python**: Windows 11 (x64), Python 3.12.10, `numpy==2.5.5`, `pillow==13.0.0`, `pytest==9.2.0` (CPU-only, `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).
- **Linux**: Not yet directly tested in version 0.1.0; pure Python + NumPy + Pillow code is platform-independent, but only the measured Windows environment is marked verified.

## Quick Start (Single-Command Reproduction)

Unzip the release archive into an empty directory and run:

```bash
python -m pip install -r requirements.txt
python -m reproduce --all
pytest -q
```

Outputs are written to `outputs/`:
- `outputs/tables/*.csv` — Recomputed CSV tables
- `outputs/figures/*.{svg,png}` — Colorblind-safe vector SVG and raster PNG figures
- `outputs/reproduction_report.json` — Automated numerical verification report (`checks_passed / checks_total`, `max_abs_diff`, and reproduction tier classification)

## Reproduction Tier & Paper Mapping

| Output | Paper ID | Reproduction Tier | Notes |
| --- | --- | --- | --- |
| `tables/l3_interaction_recomputed.csv` | Sec. 4.2 / Table 4 | Pre-aggregated marginal recomputation | Verifies `I = D_high - D_low = M_3 - M_2` (`low=25.0%`, `high=37.5%`), Arm 3 `I=-0.0113498` (`24.6%` gap shrink), Arm 5 `I=-0.0102168` (`22.9%` gap shrink). Gap shrink is relative to `M_2` only, NOT total NLL/memory/latency. |
| `tables/mixed_depth_2x2_recomputed.csv` | Fig. 3 (Core × Coda) | **Full 128-series recomputation** | Recomputes `total`, `core`, `coda`, `interaction`, `sampling`, `block_gain`, `block_vs_f2` and 95% CIs from 128 anonymized per-series rows. |
| `tables/granularity_recomputed.csv` | Fig. 3 (A8 reversal) | **Full 128-series recomputation** | Recomputes deployable mixed (`A8`, `random`, blocks `8/32/128`) vs diagnostic-only (`A8_ideal`, `oracle`, `oracle_ideal`). |
| `tables/rotate_recomputed.csv` | Fig. 4 (Block width) | **Full 128-series recomputation** | Recomputes 4-phase excess loss over `0.75*L2 + 0.25*L3` for `B=1, 32, 128` (`-69.5%` at 25.0% KV, `-68.1%` at 37.5% KV of excess loss only). |
| `tables/memory_only_summary.csv` & `figures/fig2_*.{svg,png}` | Fig. 2 | Reported summary redraw | Per-series memory-only and G1 compact arrays are not bundled; redraws verified summary means and 95% CIs. |
| `tests/test_core.py` | Core algorithms | Synthetic pure-function verification | Hand-calculated tests for 2×2 interaction, exact `joint_oracle_dp`, causal `OnlineQuota`, `paired_bootstrap`, and negative/regression guards. |

## Core Sign & Rate Conventions

- Low KV retention = `25.0%`, High KV retention = `37.5%` (**not** `100%`).
- `I = D_high - D_low = M_3 - M_2`. Negative `I` indicates that the 3rd-round benefit is larger at low KV (partial substitutability); `-I` is the extra 3rd-round gain at low KV.
- Pure-history (`A8_ideal`) and `oracle` curves are **non-deployable diagnostics** and are visually distinguished with hatching/dashed styling.

## Data Dictionary, Attribution & License Status

- See `data/DATA_DICTIONARY.md` for full file schemas and sign conventions.
- See `THIRD_PARTY_NOTICES.md` for external dependency licenses.
- **Author / Contact**: `Scra1208` (`scra.s1208@gmail.com`, independent solo research; no affiliation / ORCID omitted).
- **Licenses**:
  - Source code, tests, and packaging scripts: **Apache-2.0** (see `LICENSE` and `NOTICE`).
  - Bundled sanitized data (`data/`): **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/`).
- **Citation & DOI Linking**: `CITATION.cff` is used by GitHub's citation widget and `.zenodo.json` is used by Zenodo's GitHub integration (kept in sync; note Zenodo prioritizes `.zenodo.json` when both exist). The companion Technical Report PDFs (JA/EN) are planned to be published under a separate Zenodo Publication/Report record; once actual DOIs exist, both records can be linked via `related_identifiers` (`isSupplementTo` / `isSupplementedBy`).
