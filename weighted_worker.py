"""Reuse the frozen two-stage runner with a different dispatch policy."""

import sys
from pathlib import Path

import adaptive_worker as runner
from weighted_modes import schedule

if __name__ == "__main__":
    # This process serves a single simulation worker; no changes on disk.
    runner.schedule = schedule
    runner.worker(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
