"""
Strategy C — Metadata-Aware Chunking (Section 6.3).

Unlike Strategies A/B/D, this one doesn't change how the *text* is split —
it deliberately keeps the whole passage as a single chunk. Its job is to
maximize what's filterable at retrieval time (language, query_type,
relevance label, position, source field), per the spec's framing: "keep
title, language, source, passage ID, ... chunk position where available"
and "use metadata filters during retrieval." Precision-oriented splitting
is Strategy A/D's job; this strategy exists so retrieval can filter down to
"only passages that were the judged-relevant one, in Kannada, for
NUMERIC-type queries" before ranking even runs.
"""
from __future__ import annotations

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id


class MetadataAwareChunker:
    def chunk(
        self,
        text: str,
        *,
        passage_id: str,
        language: str,
        target_lang: str,
        query_id: int,
        query_type: str,
        is_selected_passage: bool,
        source_field: str,
    ) -> list[Chunk]:
        if not text.strip():
            return []

        metadata = ChunkMetadata(
            chunk_id=make_chunk_id(passage_id, ChunkStrategy.METADATA_AWARE, 0),
            passage_id=passage_id,
            language=language,
            target_lang=target_lang,
            chunk_strategy=ChunkStrategy.METADATA_AWARE,
            chunk_position=0,
            query_id=query_id,
            query_type=query_type,
            is_selected_passage=is_selected_passage,
            source_field=source_field,
            char_start=0,
            char_end=len(text),
        )
        return [Chunk(metadata=metadata, text=text)]
