"""
Strategy B — Sentence-Window Chunking (Section 6.2).

Each chunk is centered on one "target" sentence plus `window` sentences of
context on either side. Overlap is controlled by sentence count, not
character count, per the spec — consecutive chunks share `window` sentences
of context, which helps when the answer to a question depends on the
sentence right before or after the one that actually contains it.
"""
from __future__ import annotations

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id
from backend.chunking.sentence_split import split_sentences


class SentenceWindowChunker:
    def __init__(self, window: int = 1) -> None:
        if window < 0:
            raise ValueError("window must be >= 0")
        self.window = window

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

        chunks: list[Chunk] = []
        cursor = 0
        for target_idx in range(len(sentences)):
            lo = max(0, target_idx - self.window)
            hi = min(len(sentences), target_idx + self.window + 1)
            window_sentences = sentences[lo:hi]
            chunk_text = " ".join(window_sentences)

            char_start = text.find(window_sentences[0], cursor)
            if char_start == -1:
                char_start = cursor
            char_end = char_start + len(chunk_text)
            # Advance cursor only up to the target sentence's own start so
            # overlapping windows can still be located correctly.
            target_start = text.find(sentences[target_idx], char_start)
            cursor = target_start if target_start != -1 else char_start

            metadata = ChunkMetadata(
                chunk_id=make_chunk_id(passage_id, ChunkStrategy.SENTENCE_WINDOW, target_idx),
                passage_id=passage_id,
                language=language,
                target_lang=target_lang,
                chunk_strategy=ChunkStrategy.SENTENCE_WINDOW,
                chunk_position=target_idx,
                query_id=query_id,
                query_type=query_type,
                is_selected_passage=is_selected_passage,
                source_field=source_field,
                char_start=char_start,
                char_end=char_end,
            )
            chunks.append(Chunk(metadata=metadata, text=chunk_text))

        return chunks
