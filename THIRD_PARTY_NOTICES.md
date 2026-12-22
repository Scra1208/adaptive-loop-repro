# Third-Party Notices and Attribution

This minimal reproducibility package contains **no copied third-party source code**.
All Python modules under `reproduce/` and `tests/` are original code written for this project's CPU-only reproducibility package.

## Runtime & Test Dependencies (installed externally via pip)

| Package | License | Usage |
| --- | --- | --- |
| `numpy` | BSD-3-Clause | Numerical array operations and paired within-source bootstrap (`Generator(PCG64)`) |
| `pillow` | MIT-CMU (HPND) | Offline PNG rendering fallback for reproducible figures |
| `pytest` (optional, test only) | MIT | Unit, regression, and end-to-end verification tests |

## Project License Status

- **Pending PI approval**: No open-source license has been granted yet in this release candidate (`rc001`).
- Final license selection (e.g., MIT or Apache-2.0 for code; CC BY 4.0 for sanitized summary data and documentation) will be finalized by the user and PI prior to public release.
