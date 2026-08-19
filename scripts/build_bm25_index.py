#!/usr/bin/env python3
"""
Build one BM25 index per language from data/processed/chunks/<lang>/*.jsonl
(all splits combined into one corpus per language — a retrieval-time
conversation is scoped to one language, not mixed), and save it to
data/processed/bm25/<lang>.pkl.

Usage:
    python scripts/build_bm25_index.py
    python scripts/build_bm25_index.py --languages hi kn
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.schema import Chunk  # noqa: E402
from backend.retrieval.bm25_index import BM25Index  # noqa: E402
from backend.retrieval.text_normalize import normalize_and_tokenize  # noqa: E402

CHUNKS_DIR = REPO_ROOT / "data" / "processed" / "chunks"
BM25_DIR = REPO_ROOT / "data" / "processed" / "bm25"


def load_chunks_for_language(lang_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for f in sorted(lang_dir.glob("*.jsonl")):
        with f.open("r", encoding="utf-8") as fin:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                chunks.append(Chunk.model_validate(json.loads(line)))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", default=None)
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    parser.add_argument("--out-dir", type=Path, default=BM25_DIR)
    args = parser.parse_args()

    lang_dirs = sorted(p for p in args.chunks_dir.iterdir() if p.is_dir())
    if args.languages:
        lang_dirs = [d for d in lang_dirs if d.name in args.languages]
    if not lang_dirs:
        raise SystemExit(f"No language directories found under {args.chunks_dir}. Run build_chunks.py first.")

    reports = []
    for lang_dir in lang_dirs:
        lang = lang_dir.name
        print(f"[build-bm25] {lang} ...")
        chunks = load_chunks_for_language(lang_dir)
        if not chunks:
            print(f"  -> no chunks found, skipping")
            continue

        index = BM25Index.build(chunks)
        out_path = args.out_dir / f"{lang}.pkl"
        index.save(out_path)

        doc_lengths = [len(normalize_and_tokenize(c.text)) for c in chunks]
        report = {
            "language": lang,
            "corpus_size": len(chunks),
            "mean_doc_length_tokens": round(statistics.mean(doc_lengths), 1),
            "vocabulary_size": len({tok for c in chunks for tok in normalize_and_tokenize(c.text)}),
            "out_file": str(out_path.relative_to(REPO_ROOT)),
        }
        reports.append(report)
        print(f"  -> {report['corpus_size']} docs, vocab={report['vocabulary_size']}, "
              f"mean_len={report['mean_doc_length_tokens']} tokens -> {out_path}")

    summary_path = args.out_dir / "build_bm25_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[build-bm25] languages indexed : {len(reports)}")
    print(f"[build-bm25] summary -> {summary_path}")


if __name__ == "__main__":
    main()
