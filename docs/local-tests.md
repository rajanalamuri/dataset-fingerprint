# Local test results

CI runs the unit tests on Linux (Python 3.9-3.13) and Windows. macOS is tested locally before each
release with `make matrix` ([scripts/local_matrix.sh](../scripts/local_matrix.sh)).

**macOS 27.2.1 arm64** · commit `e55f7b6` · 2026-12-17

| Python | Result | Tests |
|---|---|---|
| 3.9 | pass | 106 passed, 17 deselected |
| 3.10 | pass | 106 passed, 17 deselected |
| 3.11 | pass | 106 passed, 17 deselected |
| 3.12 | pass | 106 passed, 17 deselected |
| 3.13 | pass | 106 passed, 17 deselected |

