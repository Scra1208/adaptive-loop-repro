# Data Dictionary and Reproduction Scope Classification

All files in `data/` are sanitized, non-textual numerical outputs from the **2K dev-audit cohort** (128 series = 4 source strata × 32 series: `base.dclm`, `base.math`, `base.stack_short`, `base.web`; single training seed). No raw corpus text, token IDs, model weights, local machine paths, or internal 64-hex series IDs are included.

## Reproduction Tier Classification

To avoid conflating summary redraws with full experimental replication, every output is explicitly classified:

1. **Full 128-series recomputation (4-cell / per-series)**: `reproduce` recomputes every mean, paired within-source bootstrap 95% CI (`reps=4000`, `seed=174`), and centered p-value from the 128 anonymized per-series rows.
   - `primary_mix_results.json` → `mixed_depth_2x2_recomputed.csv`, Fig. 3 (top panel)
   - `primary_mix_granularity.json` → `granularity_recomputed.csv`, Fig. 3 (A8 sign reversal)
   - `primary_mix_rotate.json` → `rotate_recomputed.csv`, Fig. 4
2. **Pre-aggregated marginal recomputation**: Recomputes `I`, `-I`, and `100*(M_2 - M_3)/M_2` and verifies both algebraic identities (`I = D_high - D_low = M_3 - M_2`) from the 7-digit rounded primary `stats.txt` summary lines (absolute 4-cell NLLs are not fabricated).
   - `primary_l3_stats.txt` → `l3_interaction_recomputed.csv`
3. **Reported summary redraw (per-series data not bundled)**: Redraws reported means and 95% CIs from verified summary JSON/CSV outputs; does NOT re-estimate bootstrap CIs.
   - `primary_memory_results.json`, `primary_memory_residency.json`, `primary_recent_exception.json` → `memory_only_summary.csv`, Fig. 2 (left)
   - `g1_allocation_summary.csv`, `g1_contrasts_summary.csv` → Fig. 2 (right)
4. **Synthetic pure-function verification**: Unit tests verify `compute_2x2_interaction`, `joint_oracle_dp`, `OnlineQuota`, `paired_bootstrap`, and `spearman_rank_corr` on independent hand-calculated toy examples.

## File-by-File Schema

| File | Unit | Sign Convention | Population |
| --- | --- | --- | --- |
| `primary_l3_stats.txt` | `nat/token` | `I = D_high - D_low = M_3 - M_2` (`low=25.0%`, `high=37.5%`; negative `I` = larger 3rd-round gain at low KV) | 2K dev audit, Arm 3 & Arm 5 |
| `primary_mix_results.json` | `nat/token` | `total = mixed - pure`, `core = mixed - pure_core`, `coda = mixed - split_coda`, `interaction = mixed - pure_core - split_coda + pure` (>0 = excess loss) | 128 series (4×32), 25.0% & 37.5% KV |
| `primary_mix_granularity.json` | `nat/token` | `gain_vs_f2 = f2 - mode` (>0 = better than fixed 2-round); `A8_ideal`, `oracle`, `oracle_ideal` are **diagnostic-only** | 128 series (4×32), 25.0% & 37.5% KV |
| `primary_mix_rotate.json` | `nat/token` | `loss_B = NLL(B) - (0.75*f2 + 0.25*f3)` (>0 = excess loss over sequence-level mixture) | 128 common-prefix series (multiples of 512), 4-phase average |
| `primary_memory_results.json` | `nat/token` | `primary = recent - model` (<0 = `recent` outperforms learned model) | 128 series (262,074 valid labels), Arm 3 & Arm 5 |
| `primary_memory_residency.json` | `nat/token` | Absolute NLLs (`high`, `recent`, `layer2`, `low`, `random`, `joint`/`robust`) and paired gains | 128 series, Arm 3 & Arm 5 |
| `primary_recent_exception.json` | `nat/token` | `gains.recent = recent - recent_exception` (>0 = exception better) | 128 series, Arm 3 & Arm 5 |
| `g1_allocation_summary.csv` | `nat/token` | `delta_vs_fixed2 = fixed2 - policy` (>0 = better than fixed2) | 128 series compact eval (reported summary) |
| `g1_contrasts_summary.csv` | `nat/token` | `A8_vs_* = control - A8` (>0 = A8 better) | 128 series compact eval (reported summary) |
