"""
Strategy A — Semantic / Paragraph-Aware Chunking (Section 6.1).

Starts from sentence boundaries (never splits a sentence mid-way), then
groups consecutive sentences into a chunk as long as topical similarity to
the running chunk stays above `similarity_threshold`; a drop below that
threshold is treated as a topic shift and starts a new chunk. Passages in
this dataset are short (a handful of sentences — see docs/DATASET_SCHEMA.md
"still to verify" for real percentiles once available), so in practice this
often produces one chunk per passage; the topic-shift split matters more
once passages are concatenated or the corpus includes longer documents.
"""
from __future__ import annotations

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id
from backend.chunking.sentence_split import split_sentences
from backend.chunking.similarity import SimilarityFn, bag_of_words_cosine_similarity


class SemanticChunker:
    def __init__(
        self,
        similarity_fn: SimilarityFn = bag_of_words_cosine_similarity,
        similarity_threshold: float = 0.15,
        max_chunk_chars: int = 800,
    ) -> None:
        self.similarity_fn = similarity_fn
        self.similarity_threshold = similarity_threshold
        self.max_chunk_chars = max_chunk_chars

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

        groups: list[list[str]] = [[sentences[0]]]
        for sentence in sentences[1:]:
            current_group = groups[-1]
            running_text = " ".join(current_group)
            sim = self.similarity_fn(running_text, sentence)

            would_exceed_len = len(running_text) + 1 + len(sentence) > self.max_chunk_chars
            topic_shift = sim < self.similarity_threshold

            if topic_shift or would_exceed_len:
                groups.append([sentence])
            else:
                current_group.append(sentence)

        chunks: list[Chunk] = []
        cursor = 0
        for position, group in enumerate(groups):
            chunk_text = " ".join(group)
            # Locate this group's span in the original text for traceability.
            char_start = text.find(group[0], cursor)
            if char_start == -1:
                char_start = cursor
            char_end = char_start + len(chunk_text)
            cursor = char_start

            metadata = ChunkMetadata(
                chunk_id=make_chunk_id(passage_id, ChunkStrategy.SEMANTIC, position),
                passage_id=passage_id,
                language=language,
                target_lang=target_lang,
                chunk_strategy=ChunkStrategy.SEMANTIC,
                chunk_position=position,
                query_id=query_id,
                query_type=query_type,
                is_selected_passage=is_selected_passage,
                source_field=source_field,
                char_start=char_start,
                char_end=char_end,
            )
            chunks.append(Chunk(metadata=metadata, text=chunk_text))

        return chunks
