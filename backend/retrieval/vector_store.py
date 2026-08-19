"""
Qdrant vector store wrapper (Section 7.1).

Supports two modes via one constructor:
  - Local/embedded (`path=` or default `:memory:`) — no server, no
    network, used for this sandbox and for quick local dev.
  - Remote (`url=`) — the real docker-compose Qdrant service / Qdrant
    Cloud, controlled by QDRANT_URL in .env for actual deployment.
    Qdrant Cloud specifically requires `api_key=` on every request (its
    REST layer 401s without an `api-key` header) — `url=` alone is
    sufficient for the docker-compose service (no auth on the default
    image) but not for Cloud, so `api_key` is a separate, optional
    constructor arg rather than folded into the URL.

Creates payload indexes on the metadata fields the spec calls out as
"frequently used filters" (Section 7.1) — language, chunk_strategy,
query_type, is_selected_passage — so filtered search (e.g. "only Kannada,
only metadata_aware chunks") doesn't require a full collection scan.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from backend.chunking.schema import Chunk, ChunkMetadata

FILTERABLE_PAYLOAD_FIELDS = [
    ("language", qmodels.PayloadSchemaType.KEYWORD),
    ("chunk_strategy", qmodels.PayloadSchemaType.KEYWORD),
    ("query_type", qmodels.PayloadSchemaType.KEYWORD),
    ("is_selected_passage", qmodels.PayloadSchemaType.BOOL),
    ("scale", qmodels.PayloadSchemaType.KEYWORD),
    ("query_id", qmodels.PayloadSchemaType.INTEGER),
]


class QdrantVectorStore:
    def __init__(
        self,
        collection_name: str,
        vector_size: int,
        *,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        path: Optional[str] = None,
        distance: qmodels.Distance = qmodels.Distance.COSINE,
    ) -> None:
        if url:
            self.client = QdrantClient(url=url, api_key=api_key or None)
            self._is_local = False
        else:
            self.client = QdrantClient(path=path or ":memory:")
            self._is_local = True
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.distance = distance

    def create_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection_name)
        if exists and not recreate:
            return
        if exists and recreate:
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qmodels.VectorParams(size=self.vector_size, distance=self.distance),
        )
        if self._is_local:
            # Local/embedded Qdrant does brute-force search and doesn't
            # support payload indexes — creating them here is a no-op that
            # only emits a warning. Real deployment (url= set, e.g. the
            # docker-compose service) gets full indexes, below.
            return
        for field_name, schema_type in FILTERABLE_PAYLOAD_FIELDS:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )

    def upsert_chunks(self, chunks: list[Chunk], embeddings: np.ndarray, batch_size: int = 256) -> int:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(f"chunk count ({len(chunks)}) != embedding count ({embeddings.shape[0]})")

        total = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vectors = embeddings[start : start + batch_size]

            points = []
            for chunk, vector in zip(batch_chunks, batch_vectors):
                payload = chunk.metadata.model_dump(mode="json")
                payload["text"] = chunk.text
                points.append(
                    qmodels.PointStruct(
                        id=_stable_point_id(chunk.metadata.chunk_id),
                        vector=vector.tolist(),
                        payload=payload,
                    )
                )
            self.client.upsert(collection_name=self.collection_name, points=points)
            total += len(points)
        return total

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        query_filter: Optional[qmodels.Filter] = None,
    ) -> list[qmodels.ScoredPoint]:
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            limit=top_k,
            query_filter=query_filter,
        )
        return result.points

    def count(self) -> int:
        return self.client.count(self.collection_name).count


def _stable_point_id(chunk_id: str) -> int:
    """Qdrant point IDs must be int or UUID, not arbitrary strings — derive
    a stable 63-bit int from chunk_id so re-upserting the same chunk
    overwrites rather than duplicates."""
    import hashlib

    digest = hashlib.sha256(chunk_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFFFFFFFFFF


def build_filter(**field_values: Any) -> qmodels.Filter:
    """build_filter(language="hi", chunk_strategy="semantic") -> Filter matching both."""
    conditions = [
        qmodels.FieldCondition(key=k, match=qmodels.MatchValue(value=v))
        for k, v in field_values.items()
        if v is not None
    ]
    return qmodels.Filter(must=conditions)


def chunk_from_payload(payload: dict[str, Any]) -> Chunk:
    """Inverse of the flattening `upsert_chunks` does (metadata fields +
    `text` merged into one dict for Qdrant's payload) — reconstructs a
    proper `Chunk` from a search result's payload."""
    payload = dict(payload)
    text = payload.pop("text")
    return Chunk(metadata=ChunkMetadata.model_validate(payload), text=text)
