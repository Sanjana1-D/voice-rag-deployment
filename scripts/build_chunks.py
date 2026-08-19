#!/usr/bin/env python3
"""
Build chunks from data/raw/<lang>/<split>.jsonl using all four strategies
(Section 6), write them to data/processed/chunks/<lang>/<split>.jsonl, and
report per-strategy comparison stats (Section 12.3: chunk-strategy
comparison to justify the final indexing design).

Usage:
    python scripts/build_chunks.py                       # all languages found under data/raw
    python scripts/build_chunks.py --languages hi kn
    python scripts/build_chunks.py --source-field English_passages
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.chunk_builder import build_chunks_for_record  # noqa: E402

RAW_DIR = REPO_ROOT / "data" / "raw"
CHUNKS_DIR = REPO_ROOT / "data" / "processed" / "chunks"


def discover_language_splits(raw_dir: Path, languages: list[str] | None) -> list[tuple[str, str, Path]]:
    found = []
    for lang_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        if languages and lang_dir.name not in languages:
            continue
        for f in sorted(lang_dir.glob("*.jsonl")):
            found.append((lang_dir.name, f.stem, f))
    return found


def process_file(lang: str, split: str, path: Path, out_dir: Path, source_field: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{split}.jsonl"

    strategy_counts: Counter = Counter()
    chunk_char_lengths: defaultdict[str, list[int]] = defaultdict(list)
    total_chunks = 0
    total_records = 0

    with path.open("r", encoding="utf-8") as fin, out_file.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            total_records += 1

            chunks = build_chunks_for_record(record, language=lang, source_field=source_field)
            for chunk in chunks:
                fout.write(chunk.model_dump_json() + "\n")
                strategy_key = chunk.metadata.chunk_strategy.value
                if chunk.metadata.scale:
                    strategy_key = f"{strategy_key}:{chunk.metadata.scale.value}"
                strategy_counts[strategy_key] += 1
                chunk_char_lengths[strategy_key].append(len(chunk.text))
                total_chunks += 1

    def summarize(lengths: list[int]) -> dict:
        if not lengths:
            return {"count": 0}
        return {
            "count": len(lengths),
            "mean_chars": round(statistics.mean(lengths), 1),
            "min_chars": min(lengths),
            "max_chars": max(lengths),
        }

    return {
        "language": lang,
        "split": split,
        "records_processed": total_records,
        "total_chunks_written": total_chunks,
        "chunks_per_strategy": dict(strategy_counts),
        "chunk_length_by_strategy": {k: summarize(v) for k, v in chunk_char_lengths.items()},
        "out_file": str(out_file.relative_to(REPO_ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", default=None, help="Restrict to these language codes (default: all found).")
    parser.add_argument("--source-field", default="Translated_passages", choices=["Translated_passages", "English_passages"])
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=CHUNKS_DIR)
    args = parser.parse_args()

    files = discover_language_splits(args.raw_dir, args.languages)
    if not files:
        raise SystemExit(f"No JSONL files found under {args.raw_dir}. Run make_dev_sample.py or download_dataset.py first.")

    reports = []
    for lang, split, path in files:
        print(f"[build-chunks] {lang}/{split} ...")
        report = process_file(lang, split, path, args.out_dir / lang, args.source_field)
        reports.append(report)
        print(f"  -> {report['total_chunks_written']} chunks from {report['records_processed']} records")

    summary_path = args.out_dir / "build_chunks_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")

    grand_total = sum(r["total_chunks_written"] for r in reports)
    combined_by_strategy: Counter = Counter()
    for r in reports:
        combined_by_strategy.update(r["chunks_per_strategy"])

    print(f"\n[build-chunks] files processed : {len(reports)}")
    print(f"[build-chunks] total chunks    : {grand_total}")
    print(f"[build-chunks] by strategy     : {dict(combined_by_strategy)}")
    print(f"[build-chunks] summary -> {summary_path}")


if __name__ == "__main__":
    main()
