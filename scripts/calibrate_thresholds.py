#!/usr/bin/env python3
"""
Threshold calibration CLI — Section 10.1's NOTE, run for real.

Usage:
    python scripts/calibrate_thresholds.py [--out benchmark/calibration_results.json]

See backend/evaluation/calibration.py's module docstring for the full
method and its honest limitations on this sandbox's synthetic data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.api.dependencies import get_orchestrator, reset_cached_dependencies  # noqa: E402
from backend.evaluation.calibration import (  # noqa: E402
    best_threshold_by_accuracy,
    best_threshold_by_balanced_rate,
    sweep_retrieval_confidence_threshold,
)
from backend.evaluation.query_set import build_query_set  # noqa: E402
from backend.guardrails.retrieval_confidence import DEFAULT_MIN_TOP_SCORE  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "benchmark" / "calibration_results.json")
    args = parser.parse_args()

    print("Building query set from data/raw/ ...")
    queries, summary = build_query_set()
    if summary.is_synthetic_dev_sample:
        print("*** SYNTHETIC DEV SAMPLE — this calibration is NOT submission-valid. See module docstring. ***")

    reset_cached_dependencies()
    print("Building real orchestrator ...")
    orchestrator = get_orchestrator()

    print(f"Current DEFAULT_MIN_TOP_SCORE placeholder: {DEFAULT_MIN_TOP_SCORE}")
    print("Sweeping retrieval-confidence threshold candidates 0.00-0.20 ...")
    results = sweep_retrieval_confidence_threshold(orchestrator, queries)

    print(f"\n{'threshold':>10} {'allow_ok':>9} {'block_wrongly':>14} {'block_ok':>9} {'allow_wrongly':>14} {'accuracy':>9} {'allow_rate':>11} {'block_rate':>11}")
    for r in results:
        print(
            f"{r.threshold:>10} {r.correctly_allowed_supported:>9} {r.incorrectly_blocked_supported:>14} "
            f"{r.correctly_blocked_unsupported:>9} {r.incorrectly_allowed_unsupported:>14} {r.accuracy:>9} "
            f"{r.allow_rate_supported:>11} {r.block_rate_unsupported:>11}"
        )

    accuracy_pick = best_threshold_by_accuracy(results)
    balanced_pick = best_threshold_by_balanced_rate(results)
    print(
        f"\nHighest RAW ACCURACY candidate: {accuracy_pick.threshold} (accuracy={accuracy_pick.accuracy}) — "
        f"**MISLEADING on this query set** (320 supported vs. 16 adversarial): this is threshold=0.0, "
        f"i.e. 'block nothing', because raw accuracy is dominated by the much larger supported-query group. "
        f"See calibration.py's module docstring for why this function is kept but not recommended."
    )
    print(
        f"Highest BALANCED RATE candidate (recommended starting point): {balanced_pick.threshold} "
        f"(allow_rate_supported={balanced_pick.allow_rate_supported}, block_rate_unsupported={balanced_pick.block_rate_unsupported})"
    )
    print(
        "Still NOT an auto-recommendation to apply blindly — see the full table above and "
        "backend/evaluation/calibration.py's module docstring before choosing a value, especially "
        "before this synthetic dev sample is replaced with the real dataset."
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "is_synthetic_dev_sample": summary.is_synthetic_dev_sample,
        "current_default_min_top_score": DEFAULT_MIN_TOP_SCORE,
        "candidates": [r.model_dump() for r in results],
        "highest_accuracy_candidate": accuracy_pick.model_dump(),
        "highest_accuracy_candidate_caveat": "MISLEADING on this imbalanced query set — see module docstring. Reported for transparency, not as a recommendation.",
        "highest_balanced_rate_candidate": balanced_pick.model_dump(),
    }
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")
    if summary.is_synthetic_dev_sample:
        print("*** Re-run after a real dataset download for a submission-valid calibration. ***")


if __name__ == "__main__":
    main()
