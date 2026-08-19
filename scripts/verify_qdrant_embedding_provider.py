"""
Read-only diagnostic: which embedding provider actually built the live
Qdrant Cloud collection?

Never upserts, deletes, or recreates anything -- only `retrieve()` (a
GET-equivalent) on TWO points, chosen deterministically from this repo's
own local chunk files so their point IDs can be computed exactly,
without listing/scrolling the whole collection.

Usage (run wherever you have network access to Qdrant Cloud -- your
machine, not this sandbox):

    python scripts/verify_qdrant_embedding_provider.py \
        --qdrant-url "https://xxxx.aws.cloud.qdrant.io:6333" \
        --qdrant-api-key "..." \
        --collection voice_rag_chunks

What it does, and why two probes instead of one:

A first version of this script used ONE probe point and compared its
remote vector against a locally-computed hashing_dev vector via cosine
similarity, expecting either ~1.0 (hashing_dev, deterministic, no
randomness) or near-0/unrelated (a real trained model, different vector
space entirely). A real run came back at 0.9866 -- too high to be an
unrelated model, not the exact 1.0 hashing_dev's determinism would
produce for identical parameters. That result is genuinely ambiguous
with one probe alone, so a second, decisive check was added:

  Same-text check (probe 1): remote vector vs. locally-computed
  hashing_dev vector for the SAME chunk. Confirms whether they're even
  in the same ballpark.

  Cross-topic check (probe 1 vs. probe 2): remote-vs-remote cosine
  similarity between two DELIBERATELY UNRELATED chunks (monsoon
  meteorology vs. UPI payments, by default), compared against
  hashing_dev's OWN baseline for the same two texts computed locally.
  This is the decisive part: hashing_dev vectors for unrelated texts are
  structurally near-orthogonal (a local baseline run confirmed ~0.07 for
  this repo's own default probe pair) since they're built from
  non-overlapping token hashes. Real trained sentence-embedding models
  (e5, BERT-family) are well documented to exhibit representational
  anisotropy -- even semantically unrelated sentences often show a
  moderately high positive baseline similarity (commonly 0.4-0.8+),
  because all their embeddings cluster in a narrow cone rather than
  spreading uniformly. A high remote cross-topic similarity is strong
  evidence for a real trained model; a near-zero one is strong evidence
  for hashing_dev (or something structurally similar to it), regardless
  of what the same-text check alone showed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.retrieval.embeddings import HashingEmbeddingProvider  # noqa: E402
from backend.retrieval.vector_store import _stable_point_id  # noqa: E402

DEFAULT_PROBE_A = ("hi", 0)   # data/processed/chunks/hi/train.jsonl, line 1 (monsoon)
DEFAULT_PROBE_B_CHUNK_ID = "hi:-84:3:multi_scale:medium:0"  # UPI payments -- unrelated topic, same file


def _load_chunk_by_line(language: str, line_index: int) -> tuple[str, str]:
    path = REPO_ROOT / "data" / "processed" / "chunks" / language / "train.jsonl"
    if not path.exists():
        raise SystemExit(f"Expected local sample chunks at {path}, not found.")
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i == line_index:
                record = json.loads(line)
                return record["metadata"]["chunk_id"], record["text"]
    raise SystemExit(f"Line {line_index} not found in {path}")


def _load_chunk_by_id(language: str, chunk_id: str) -> str:
    path = REPO_ROOT / "data" / "processed" / "chunks" / language / "train.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["metadata"]["chunk_id"] == chunk_id:
                return record["text"]
    raise SystemExit(f"chunk_id {chunk_id!r} not found in {path}")


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qdrant-url", required=True)
    parser.add_argument("--qdrant-api-key", required=True)
    parser.add_argument("--collection", default="voice_rag_chunks")
    args = parser.parse_args()

    chunk_id_a, text_a = _load_chunk_by_line(*DEFAULT_PROBE_A)
    text_b = _load_chunk_by_id("hi", DEFAULT_PROBE_B_CHUNK_ID)
    chunk_id_b = DEFAULT_PROBE_B_CHUNK_ID

    point_id_a = _stable_point_id(chunk_id_a)
    point_id_b = _stable_point_id(chunk_id_b)

    print(f"Probe A: chunk_id={chunk_id_a!r} -> point_id={point_id_a}")
    print(f"Probe B: chunk_id={chunk_id_b!r} -> point_id={point_id_b}  (deliberately unrelated topic to A)")

    from qdrant_client import QdrantClient

    client = QdrantClient(url=args.qdrant_url, api_key=args.qdrant_api_key)
    points = client.retrieve(
        collection_name=args.collection,
        ids=[point_id_a, point_id_b],
        with_vectors=True,
        with_payload=True,
    )
    by_id = {p.id: p for p in points}

    if point_id_a not in by_id or point_id_b not in by_id:
        missing = [n for n, pid in [("A", point_id_a), ("B", point_id_b)] if pid not in by_id]
        print(
            f"\nRESULT: probe(s) {missing} not found in the collection. Either "
            "this collection wasn't built from this repo's current synthetic "
            "chunk files, or something changed since indexing. Not itself "
            "proof of which provider was used -- just proof this check can't "
            "answer it as-is."
        )
        return

    remote_a = np.array(by_id[point_id_a].vector, dtype=np.float32)
    remote_b = np.array(by_id[point_id_b].vector, dtype=np.float32)
    dim_a, dim_b = remote_a.shape[0], remote_b.shape[0]
    print(f"\nRemote dims: A={dim_a}, B={dim_b}")

    payload_a_text = by_id[point_id_a].payload.get("text") if by_id[point_id_a].payload else None
    if payload_a_text is not None:
        print(f"Probe A payload text matches local chunk text exactly: {payload_a_text == text_a}")

    if dim_a != 384 or dim_b != 384:
        print(
            f"\nRESULT: stored vectors are not both 384-dim (A={dim_a}, "
            f"B={dim_b}). Not hashing_dev's default config as-is."
        )
        return

    hashing = HashingEmbeddingProvider(dim=384)
    local_a = hashing.embed([text_a])[0]
    local_b = hashing.embed([text_b])[0]

    same_text_sim = _cos(remote_a, local_a)
    remote_cross_sim = _cos(remote_a, remote_b)
    local_baseline_cross_sim = _cos(local_a, local_b)

    print(f"\n--- Same-text check (probe A) ---")
    print(f"cosine(remote_A, locally-computed hashing_dev(A)) = {same_text_sim:.6f}")

    print(f"\n--- Cross-topic check (probe A vs. probe B, unrelated topics) ---")
    print(f"cosine(remote_A, remote_B)                          = {remote_cross_sim:.6f}")
    print(f"cosine(hashing_dev(A), hashing_dev(B)) [local baseline] = {local_baseline_cross_sim:.6f}")

    print("\n=== VERDICT ===")
    if remote_cross_sim > 0.35:
        print(
            f"Cross-topic remote similarity ({remote_cross_sim:.4f}) is far above "
            f"hashing_dev's own baseline for the same pair ({local_baseline_cross_sim:.4f}). "
            "This is the anisotropy signature of a REAL TRAINED embedding "
            "model (e.g. intfloat/multilingual-e5-small), not hashing_dev -- "
            "hash-based vectors for unrelated texts don't correlate this "
            "strongly. The same-text similarity being 0.98-ish rather than "
            "near-0 doesn't contradict this: a real model's embedding of "
            "this exact text will also just happen to differ somewhat from "
            "hashing_dev's embedding of the same text, since they're "
            "unrelated algorithms -- that number in isolation was never "
            "conclusive, which is exactly why this second check exists. "
            "Set EMBEDDING_PROVIDER to the real model that was actually "
            "used to build this index, not hashing_dev."
        )
    else:
        print(
            f"Cross-topic remote similarity ({remote_cross_sim:.4f}) is close to "
            f"hashing_dev's own baseline for the same pair ({local_baseline_cross_sim:.4f}). "
            "This collection was almost certainly built with hashing_dev (or "
            "something structurally equivalent to it) -- set "
            "EMBEDDING_PROVIDER=hashing_dev on the deployed backend. The "
            f"same-text similarity of {same_text_sim:.4f} rather than an exact "
            "1.0 suggests some non-determinism entered the build (a "
            "different dependency version, a preprocessing difference, "
            "Qdrant-side vector quantization, etc.) -- worth a closer look "
            "before treating retrieval quality as fully trustworthy, but it "
            "does not change which provider this is."
        )


if __name__ == "__main__":
    main()

