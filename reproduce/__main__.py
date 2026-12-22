"""CLI entry point: python -m reproduce --all"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reproduce.pipeline import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, run_reproduction


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m reproduce",
        description="CPU-only reproducibility pipeline for Adaptive Memory and Compute Allocation in Looped Transformers.",
    )
    ap.add_argument("--all", action="store_true", help="Recompute all tables, figures, and numerical verification checks.")
    ap.add_argument("--tables", action="store_true", help="Generate recomputed CSV tables.")
    ap.add_argument("--figures", action="store_true", help="Generate SVG and PNG figures.")
    ap.add_argument("--verify", action="store_true", help="Run strict numerical verification checks.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to sanitized primary data directory.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for tables, figures, and report.")
    args = ap.parse_args(argv)

    do_all = args.all or not (args.tables or args.figures or args.verify)
    report = run_reproduction(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        make_tables=do_all or args.tables,
        make_figures=do_all or args.figures,
        verify=do_all or args.verify,
    )
    print(
        f"REPRODUCTION {report['status']}: "
        f"{report['checks_passed']}/{report['checks_total']} checks passed "
        f"(max_abs_diff={report['max_abs_diff']:.3e}), "
        f"figures={len(report['figures_generated'])}, out_dir={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
