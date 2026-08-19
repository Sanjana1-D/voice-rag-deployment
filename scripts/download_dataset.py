#!/usr/bin/env python3
"""
Download ai4bharat/MSMARCO-XI to data/raw/<lang>/<split>.jsonl.

Run this where huggingface.co is reachable (not this sandbox — see
PROGRESS.md). Requires `pip install datasets` and, if the dataset is or
becomes gated, `huggingface-cli login` / HF_TOKEN in .env.

The full dataset is 11.45M rows / 55.6 GB across 14 language configs
(Section 3 background: https://huggingface.co/datasets/ai4bharat/MSMARCO-XI).
Default behavior streams rows rather than materializing the whole config in
memory, and caps rows per (language, split) via --max-rows so a laptop can
pull a workable slice; pass --max-rows 0 for the full split.

Examples:
    # Small workable slice across a few Indic languages, for local dev
    python scripts/download_dataset.py --languages hi kn ta --max-rows 5000

    # Full pull for a specific language (large — streams to disk)
    python scripts/download_dataset.py --languages hi --splits train validation --max-rows 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dataset_schema import SPLITS, SUPPORTED_LANGUAGES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--languages",
        nargs="+",
        default=list(SUPPORTED_LANGUAGES.keys()),
        choices=list(SUPPORTED_LANGUAGES.keys()),
        help="Language config codes to pull (default: all 14).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(SPLITS),
        choices=list(SPLITS),
        help="Splits to pull per language (default: both).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=5000,
        help="Max rows per (language, split). 0 = no limit (full split; large). Default: 5000.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RAW_DIR,
        help=f"Output directory (default: {RAW_DIR}).",
    )
    return parser.parse_args()


def download_one(lang: str, split: str, max_rows: int, out_dir: Path) -> dict:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The `datasets` package is required: pip install -r backend/requirements.txt"
        ) from exc

    print(f"[download] {lang}/{split} (max_rows={'all' if max_rows == 0 else max_rows}) ...")
    ds = load_dataset("ai4bharat/MSMARCO-XI", lang, split=split, streaming=True)

    out_path = out_dir / lang
    out_path.mkdir(parents=True, exist_ok=True)
    out_file = out_path / f"{split}.jsonl"

    written = 0
    with out_file.open("w", encoding="utf-8") as f:
        for row in ds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
            if max_rows and written >= max_rows:
                break
            if written % 1000 == 0:
                print(f"  ... {written} rows")

    print(f"[download] {lang}/{split} -> {out_file} ({written} rows)")
    return {"language": lang, "split": split, "rows_written": written, "path": str(out_file)}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for lang in args.languages:
        for split in args.splits:
            summary.append(download_one(lang, split, args.max_rows, args.out_dir))

    summary_path = args.out_dir / "download_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[download] wrote summary -> {summary_path}")
    print("[download] next: python scripts/inspect_dataset.py")


if __name__ == "__main__":
    main()
