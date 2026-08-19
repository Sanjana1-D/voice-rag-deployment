#!/usr/bin/env python3
"""
Compute embeddings for chunks in data/processed/chunks/<lang>/<split>.jsonl
and write them to data/processed/embeddings/<lang>/<split>.jsonl (one line
per chunk: {"chunk_id": ..., "embedding": [...], "provider": ...}).

Embeddings are kept in a separate file from the chunk text/metadata
(rather than inlined into the chunk files) so re-embedding with a
different provider doesn't require re-chunking, and so build_index.py can
join them back together by chunk_id.

Default provider is the offline hashing_dev stand-in (see
backend/retrieval/embeddings.py for why) — pass --provider
sentence_transformers wherever you have Hugging Face access for the real
multilingual model.

Usage:
    python scripts/build_embeddings.py
    python scripts/build_embeddings.py --languages hi kn --provider sentence_transformers
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.retrieval.embeddings import get_embedding_provider  # noqa: E402

CHUNKS_DIR = REPO_ROOT / "data" / "processed" / "chunks"
EMBEDDINGS_DIR = REPO_ROOT / "data" / "processed" / "embeddings"


def discover_chunk_files(chunks_dir: Path, languages: list[str] | None) -> list[tuple[str, str, Path]]:
    found = []
    for lang_dir in sorted(p for p in chunks_dir.iterdir() if p.is_dir()):
        if languages and lang_dir.name not in languages:
            continue
        for f in sorted(lang_dir.glob("*.jsonl")):
            found.append((lang_dir.name, f.stem, f))
    return found


def embed_file(path: Path, out_path: Path, provider, batch_size: int) -> dict:
    chunk_ids: list[str] = []
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            chunk_ids.append(obj["metadata"]["chunk_id"])
            # e5-style "passage: " prefix convention — harmless for the
            # hashing provider, required for correct e5 behavior for real use.
            texts.append("passage: " + obj["text"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as fout:
        for start in range(0, len(texts), batch_size):
            batch_ids = chunk_ids[start : start + batch_size]
            batch_texts = texts[start : start + batch_size]
            vectors = provider.embed(batch_texts)
            for cid, vec in zip(batch_ids, vectors):
                fout.write(json.dumps({"chunk_id": cid, "embedding": vec.tolist(), "provider": provider.name}) + "\n")
                written += 1

    elapsed = time.time() - t0
    return {"chunks_embedded": written, "seconds": round(elapsed, 2), "dim": provider.dim}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", default=None)
    parser.add_argument("--provider", default="hashing_dev", choices=["hashing_dev", "sentence_transformers"])
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-base", help="Only used with --provider sentence_transformers")
    parser.add_argument("--dim", type=int, default=384, help="Only used with --provider hashing_dev")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    parser.add_argument("--out-dir", type=Path, default=EMBEDDINGS_DIR)
    args = parser.parse_args()

    if args.provider == "hashing_dev":
        provider = get_embedding_provider("hashing_dev", dim=args.dim)
        print("[build-embeddings] WARNING: using offline hashing_dev provider — "
              "these are NOT semantic embeddings, see backend/retrieval/embeddings.py. "
              "Use --provider sentence_transformers wherever you have HF access.")
    else:
        provider = get_embedding_provider("sentence_transformers", model_name=args.model_name)

    files = discover_chunk_files(args.chunks_dir, args.languages)
    if not files:
        raise SystemExit(f"No chunk files found under {args.chunks_dir}. Run build_chunks.py first.")

    reports = []
    for lang, split, path in files:
        out_path = args.out_dir / lang / f"{split}.jsonl"
        print(f"[build-embeddings] {lang}/{split} ...")
        report = embed_file(path, out_path, provider, args.batch_size)
        report.update({"language": lang, "split": split, "out_file": str(out_path.relative_to(REPO_ROOT))})
        reports.append(report)
        print(f"  -> {report['chunks_embedded']} chunks embedded in {report['seconds']}s (dim={report['dim']})")

    summary_path = args.out_dir / "build_embeddings_summary.json"
    summary_path.write_text(json.dumps({"provider": provider.name, "files": reports}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[build-embeddings] provider: {provider.name}")
    print(f"[build-embeddings] summary -> {summary_path}")
    print("[build-embeddings] next: python scripts/build_index.py")


if __name__ == "__main__":
    main()
