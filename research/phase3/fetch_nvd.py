"""Fetch NVD CVEs for the Phase 3 test pool, with L16's keep rule (one primary CWE, English description, CVSS 3.1). Cached per week, resumable.
Ranges: 2025-05-01..2025-12-31 (after Foundation-sec's stated April 2025 data cutoff, newer than the 2022-2024 training CVEs) and 2026-12-01..2026-12-06."""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import l16_data as D

CACHE = Path.home() / "slmesh-work/phase3/nvd"
RANGES = [(dt.date(2025, 5, 1), dt.date(2025, 12, 31)), (dt.date(2026, 12, 1), dt.date(2026, 12, 6))]

if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    for lo, hi in RANGES:
        for start, end in D.weeks(lo, hi):
            print(start, len(D.nvd_week(start, end, CACHE)), flush=True)
    print("done")
