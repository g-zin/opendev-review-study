"""One-command reproducible pipeline runner for the OpenDev November 2026 review study.

Default workflow (from data/opendev_nov2026_raw.json.gz):
    python run_all.py
        1. clean        -> src/clean_data.py
        2. analyze      -> src/analyze.py (H1-H4 + Holm-Bonferroni FWER master summary)
        3. case_studies -> src/case_studies.py (C1-C6 metrics, timelines, verbatim quotes)
        4. visualize    -> src/visualize.py (Figures 1-5 at 300 DPI)
        5. tests        -> pytest (full unit, data-integrity, statistical & case-study suite)

Pass --collect to re-download raw November 2026 changes from live OpenDev Gerrit first.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent


def run_stage(name: str, cmd: list[str]) -> float:
    """Execute one pipeline stage as a subprocess and return elapsed seconds."""
    print(f"\n{'=' * 78}")
    print(f"[STAGE] {name}: {' '.join(cmd)}")
    print(f"{'=' * 78}")
    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        raise RuntimeError(f"Stage '{name}' failed with exit code {result.returncode}")
    print(f"[OK] {name} completed in {elapsed:.1f}s")
    return elapsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the full OpenDev Nov 2026 code review study pipeline."
    )
    parser.add_argument(
        "--collect",
        action="store_true",
        help="Re-download raw November 2026 data from live https://review.opendev.org before cleaning.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip the final pytest verification stage.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    py = sys.executable

    stages: list[tuple[str, list[str]]] = []
    if args.collect:
        stages.append(("collect", [py, "src/collect_opendev.py"]))
    stages.extend(
        [
            ("clean", [py, "src/clean_data.py"]),
            ("analyze", [py, "src/analyze.py"]),
            ("case_studies", [py, "src/case_studies.py"]),
            ("visualize", [py, "src/visualize.py"]),
        ]
    )
    if not args.skip_tests:
        stages.append(("tests", [py, "-m", "pytest", "-v"]))

    total_t0 = time.perf_counter()
    timings: list[tuple[str, float]] = []
    try:
        for name, cmd in stages:
            timings.append((name, run_stage(name, cmd)))
    except RuntimeError as exc:
        print(f"\n[FAILED] {exc}", file=sys.stderr)
        return 1

    total_elapsed = time.perf_counter() - total_t0
    print(f"\n{'=' * 78}")
    print(f"[ALL STAGES PASSED] Total time: {total_elapsed:.1f}s")
    for name, sec in timings:
        print(f"  - {name:14s}: {sec:.1f}s")
    print(f"{'=' * 78}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
