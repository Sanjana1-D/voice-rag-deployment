#!/usr/bin/env python3
"""
Join data/processed/chunks/ + data/processed/embeddings/ (by chunk_id) and
upsert into a Qdrant collection (Section 7.1), creating payload indexes on
the frequently-filtered metadata fields.

Local/embedded mode by default (no server needed — good for dev and for
this sandbox). Pass --qdrant-url to target the docker-compose service or
Qdrant Cloud instead (reads QDRANT_URL from .env if not given explicitly).

Usage:
    python scripts/build_index.py                       # local, all languages
    python scripts/build_index.py --qdrant-url http://localhost:6333 --recreate
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from backend.chunking.schema import Chunk  # noqa: E402
from backend.retrieval.vector_store import QdrantVectorStore  # noqa: E402

CHUNKS_DIR = REPO_ROOT / "data" / "processed" / "chunks"
EMBEDDINGS_DIR = REPO_ROOT / "data" / "processed" / "embeddings"
DEFAULT_QDRANT_LOCAL_PATH = REPO_ROOT / "data" / "processed" / "qdrant_local"


def discover_pairs(chunks_dir: Path, embeddings_dir: Path, languages: list[str] | None) -> list[tuple[str, str, Path, Path]]:
    pairs = []
    for lang_dir in sorted(p for p in chunks_dir.iterdir() if p.is_dir()):
        if languages and lang_dir.name not in languages:
            continue
        for chunk_file in sorted(lang_dir.glob("*.jsonl")):
            split = chunk_file.stem
            embed_file = embeddings_dir / lang_dir.name / f"{split}.jsonl"
            if not embed_file.exists():
                print(f"[build-index] WARNING: no embeddings for {lang_dir.name}/{split}, skipping "
                      f"(expected {embed_file}) — run build_embeddings.py first")
                continue
            pairs.append((lang_dir.name, split, chunk_file, embed_file))
    return pairs


def load_pair(chunk_file: Path, embed_file: Path) -> tuple[list[Chunk], np.ndarray]:
    chunks_by_id: dict[str, Chunk] = {}
    with chunk_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            chunk = Chunk.model_validate(obj)
            chunks_by_id[chunk.metadata.chunk_id] = chunk

    ordered_chunks: list[Chunk] = []
    vectors: list[list[float]] = []
    with embed_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj["chunk_id"]
            if cid not in chunks_by_id:
                continue  # embedding for a chunk that no longer exists (stale file) — skip, don't crash
            ordered_chunks.append(chunks_by_id[cid])
            vectors.append(obj["embedding"])

    return ordered_chunks, np.array(vectors, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--languages", nargs="+", default=None)
    parser.add_argument("--collection", default=os.environ.get("QDRANT_COLLECTION", "voice_rag_chunks"))
    parser.add_argument("--qdrant-url", default=os.environ.get("QDRANT_URL"))
    parser.add_argument(
        "--qdrant-api-key",
        default=os.environ.get("QDRANT_API_KEY"),
        help="Required for Qdrant Cloud; unused for the docker-compose service or local mode.",
    )
    parser.add_argument("--qdrant-local-path", type=Path, default=DEFAULT_QDRANT_LOCAL_PATH)
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate the collection first.")
    parser.add_argument("--chunks-dir", type=Path, default=CHUNKS_DIR)
    parser.add_argument("--embeddings-dir", type=Path, default=EMBEDDINGS_DIR)
    args = parser.parse_args()

    pairs = discover_pairs(args.chunks_dir, args.embeddings_dir, args.languages)
    if not pairs:
        raise SystemExit("No (chunks, embeddings) pairs found. Run build_chunks.py then build_embeddings.py first.")

    store: QdrantVectorStore | None = None
    total_upserted = 0

    for lang, split, chunk_file, embed_file in pairs:
        print(f"[build-index] {lang}/{split} ...")
        chunks, vectors = load_pair(chunk_file, embed_file)
        if not chunks:
            print("  -> nothing to index, skipping")
            continue

        if store is None:
            store = QdrantVectorStore(
                collection_name=args.collection,
                vector_size=vectors.shape[1],
                url=args.qdrant_url,
                api_key=args.qdrant_api_key if args.qdrant_url else None,
                path=None if args.qdrant_url else str(args.qdrant_local_path),
            )
            store.create_collection(recreate=args.recreate)
            print(f"  collection '{args.collection}' ready (vector_size={vectors.shape[1]}, "
                  f"mode={'remote:' + args.qdrant_url if args.qdrant_url else 'local:' + str(args.qdrant_local_path)})")

        n = store.upsert_chunks(chunks, vectors)
        total_upserted += n
        print(f"  -> upserted {n} points")

    if store is None:
        raise SystemExit("Nothing was indexed.")

    print(f"\n[build-index] total points upserted : {total_upserted}")
    print(f"[build-index] collection count       : {store.count()}")
    print(f"[build-index] collection name        : {args.collection}")


if __name__ == "__main__":
    main()
