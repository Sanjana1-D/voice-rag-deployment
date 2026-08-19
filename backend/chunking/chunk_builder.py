"""
Orchestrates all four chunking strategies (Section 6) over MSMARCO-XI
records. One call to `build_chunks_for_record` walks every passage in a
record and returns chunks from all four strategies, each carrying
`chunk_strategy` in its metadata — so the same corpus can be indexed once
and filtered/compared by strategy later (Section 12.3 ablations: "Single
chunk strategy" vs "Multi-strategy chunking").

Indexes `Translated_passages` by default (the language the voice query will
arrive in — see docs/DATASET_SCHEMA.md "Implications for our pipeline"),
with `English_passages` available via `source_field="English_passages"` for
comparison/debugging.
"""
from __future__ import annotations

from typing import Any

from backend.chunking.schema import Chunk, make_passage_id
from backend.chunking.strategy_metadata_aware import MetadataAwareChunker
from backend.chunking.strategy_multiscale import MultiScaleChunker
from backend.chunking.strategy_semantic import SemanticChunker
from backend.chunking.strategy_sentence_window import SentenceWindowChunker

_SEMANTIC = SemanticChunker()
_SENTENCE_WINDOW = SentenceWindowChunker()
_METADATA_AWARE = MetadataAwareChunker()
_MULTI_SCALE = MultiScaleChunker()


def build_chunks_for_record(record: dict[str, Any], *, language: str, source_field: str = "Translated_passages") -> list[Chunk]:
    """record: one parsed MSMARCO-XI row (validated against dataset_schema.MSMarcoXIRecord upstream)."""
    query_id = record["query_id"]
    query_type = record["query_type"]
    target_lang = record["target_lang"]
    passages = record["passages"]
    texts = passages[source_field]
    is_selected = passages["is_selected"]

    all_chunks: list[Chunk] = []
    for passage_index, (text, selected_flag) in enumerate(zip(texts, is_selected)):
        if not text or not text.strip():
            continue

        passage_id = make_passage_id(language, query_id, passage_index)
        common = dict(
            passage_id=passage_id,
            language=language,
            target_lang=target_lang,
            query_id=query_id,
            query_type=query_type,
            is_selected_passage=bool(selected_flag),
            source_field=source_field,
        )

        all_chunks.extend(_SEMANTIC.chunk(text, **common))
        all_chunks.extend(_SENTENCE_WINDOW.chunk(text, **common))
        all_chunks.extend(_METADATA_AWARE.chunk(text, **common))
        all_chunks.extend(_MULTI_SCALE.chunk(text, **common))

    return all_chunks
