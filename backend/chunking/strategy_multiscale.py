"""
Strategy D — Multi-Scale Chunking (Section 6.4).

Produces three parallel representations of the same passage at different
granularities, each tagged with `scale` in its metadata so retrieval can
choose (or the evaluation harness can compare — Section 12.3 ablations):

  - small:  one sentence per chunk — best for precise fact/entity lookup.
  - medium: overlapping windows of ~3 sentences — balances context and precision.
  - large:  the whole passage as one chunk — preserves broader context.

Small/medium reuse the sentence splitter directly; medium reuses the
sentence-window logic at a wider window than Strategy B's default so the
two strategies are meaningfully different, not aliases of each other.
"""
from __future__ import annotations

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkScale, ChunkStrategy, make_scaled_chunk_id
from backend.chunking.sentence_split import split_sentences


class MultiScaleChunker:
    def __init__(self, medium_window: int = 1) -> None:
        # medium_window=1 -> windows of up to 3 sentences (target ± 1),
        # deliberately the same shape as Strategy B but produced here under
        # its own strategy/scale tag for direct ablation comparison.
        self.medium_window = medium_window

    def _build(
        self,
        scale: ChunkScale,
        texts_with_spans: list[tuple[str, int, int]],
        *,
        passage_id: str,
        language: str,
        target_lang: str,
        query_id: int,
        query_type: str,
        is_selected_passage: bool,
        source_field: str,
    ) -> list[Chunk]:
        chunks = []
        for position, (chunk_text, char_start, char_end) in enumerate(texts_with_spans):
            metadata = ChunkMetadata(
                chunk_id=make_scaled_chunk_id(passage_id, ChunkStrategy.MULTI_SCALE, scale, position),
                passage_id=passage_id,
                language=language,
                target_lang=target_lang,
                chunk_strategy=ChunkStrategy.MULTI_SCALE,
                chunk_position=position,
                scale=scale,
                query_id=query_id,
                query_type=query_type,
                is_selected_passage=is_selected_passage,
                source_field=source_field,
                char_start=char_start,
                char_end=char_end,
            )
            chunks.append(Chunk(metadata=metadata, text=chunk_text))
        return chunks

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
        sentences = split_sentences(text)
        if not sentences:
            return []

        common_kwargs = dict(
            passage_id=passage_id,
            language=language,
            target_lang=target_lang,
            query_id=query_id,
            query_type=query_type,
            is_selected_passage=is_selected_passage,
            source_field=source_field,
        )

        # --- small: one chunk per sentence ---
        small_spans = []
        cursor = 0
        for s in sentences:
            start = text.find(s, cursor)
            if start == -1:
                start = cursor
            small_spans.append((s, start, start + len(s)))
            cursor = start + len(s)
        small_chunks = self._build(ChunkScale.SMALL, small_spans, **common_kwargs)

        # --- medium: overlapping windows of sentences ---
        medium_spans = []
        cursor = 0
        for i in range(len(sentences)):
            lo = max(0, i - self.medium_window)
            hi = min(len(sentences), i + self.medium_window + 1)
            window_text = " ".join(sentences[lo:hi])
            start = text.find(sentences[lo], cursor if lo == 0 else 0)
            if start == -1:
                start = 0
            medium_spans.append((window_text, start, start + len(window_text)))
        medium_chunks = self._build(ChunkScale.MEDIUM, medium_spans, **common_kwargs)

        # --- large: whole passage, single chunk ---
        large_chunks = self._build(ChunkScale.LARGE, [(text, 0, len(text))], **common_kwargs)

        return small_chunks + medium_chunks + large_chunks
