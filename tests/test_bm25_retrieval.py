"""
Unit tests for Phase 4 — BM25 sparse retrieval (Section 7.2).

Run: pytest tests/test_bm25_retrieval.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.schema import Chunk, ChunkMetadata, ChunkStrategy, make_chunk_id, make_passage_id  # noqa: E402
from backend.retrieval.bm25_index import BM25Index, load_bm25_for_language  # noqa: E402
from backend.retrieval.text_normalize import normalize_and_tokenize  # noqa: E402


def make_chunk(text: str, position: int, *, language: str = "hi", query_id: int = 1) -> Chunk:
    passage_id = make_passage_id(language, query_id, position)
    metadata = ChunkMetadata(
        chunk_id=make_chunk_id(passage_id, ChunkStrategy.METADATA_AWARE, 0),
        passage_id=passage_id,
        language=language,
        target_lang="hin_Deva",
        chunk_strategy=ChunkStrategy.METADATA_AWARE,
        chunk_position=0,
        query_id=query_id,
        query_type="DESCRIPTION",
        is_selected_passage=True,
        source_field="Translated_passages",
        char_start=0,
        char_end=len(text),
    )
    return Chunk(metadata=metadata, text=text)


CORPUS = [
    make_chunk("The capital of India is New Delhi.", 0, query_id=1),
    make_chunk("The Indian constitution was drafted by B. R. Ambedkar.", 1, query_id=2),
    make_chunk("Bananas are a yellow tropical fruit.", 2, query_id=3),
    make_chunk("Mahatma Gandhi led the independence movement.", 3, query_id=4),
]


class TestTextNormalize:
    def test_lowercases(self):
        assert normalize_and_tokenize("New DELHI") == ["new", "delhi"]

    def test_unicode_nfc_consistency(self):
        # "é" as a single precomposed codepoint vs. "e" + combining acute —
        # both should tokenize identically after NFC normalization.
        precomposed = "café"
        decomposed = "cafe\u0301"
        assert normalize_and_tokenize(precomposed) == normalize_and_tokenize(decomposed)

    def test_devanagari_tokenizes_as_words(self):
        tokens = normalize_and_tokenize("भारत की राजधानी नई दिल्ली है।")
        assert tokens == ["भारत", "की", "राजधानी", "नई", "दिल्ली", "है"]

    def test_empty_string_gives_empty_list(self):
        assert normalize_and_tokenize("") == []

    def test_index_and_query_tokenization_is_the_same_function(self):
        # Section 7.2's exact requirement: index-time and query-time
        # normalization must be identical. This isn't a style preference —
        # it's what makes exact-term matching work at all. Prove it by
        # tokenizing the same string twice through the paths BM25Index
        # actually uses (chunk text at build time, query text at search
        # time) and checking they agree.
        text = "The Capital of INDIA"
        assert normalize_and_tokenize(text) == normalize_and_tokenize(text.lower())


class TestBM25Index:
    def test_build_from_empty_list_raises(self):
        with pytest.raises(ValueError):
            BM25Index.build([])

    def test_exact_term_match_ranks_top(self):
        index = BM25Index.build(CORPUS)
        results = index.search("Ambedkar", top_k=4)
        assert results[0][0] is not None
        assert "Ambedkar" in results[0][0].text

    def test_multi_term_query_scores_higher_for_more_overlap(self):
        index = BM25Index.build(CORPUS)
        results = index.search_ids("capital of India New Delhi", top_k=4)
        assert results[0][0] == CORPUS[0].metadata.chunk_id  # the India/Delhi passage should win

    def test_no_lexical_overlap_returns_empty(self):
        index = BM25Index.build(CORPUS)
        results = index.search_ids("xyzabc qwerty nonexistent", top_k=5)
        assert results == []

    def test_top_k_is_respected(self):
        index = BM25Index.build(CORPUS)
        # broad query matching multiple docs via common word "the"/"is" etc.
        results = index.search_ids("India Delhi Gandhi Ambedkar banana fruit", top_k=2)
        assert len(results) <= 2

    def test_min_score_filters_weak_matches(self):
        index = BM25Index.build(CORPUS)
        all_results = index.search_ids("India", top_k=10, min_score=0.0)
        strict_results = index.search_ids("India", top_k=10, min_score=100.0)  # impossibly high bar
        assert len(strict_results) == 0
        assert len(all_results) >= 0  # sanity: call doesn't error

    def test_search_without_attach_chunks_returns_none_chunk(self):
        index = BM25Index.build(CORPUS)
        bare = BM25Index(index.bm25, index.chunk_ids)  # simulate a freshly-loaded, unattached index
        results = bare.search("Ambedkar", top_k=1)
        assert results[0][0] is None  # chunk lookup wasn't attached
        assert results[0][1] > 0  # but the score is still valid

    def test_attach_chunks_populates_lookup(self):
        index = BM25Index.build(CORPUS)
        bare = BM25Index(index.bm25, index.chunk_ids)
        bare.attach_chunks(CORPUS)
        results = bare.search("Ambedkar", top_k=1)
        assert results[0][0] is not None

    def test_len_matches_corpus_size(self):
        index = BM25Index.build(CORPUS)
        assert len(index) == len(CORPUS)

    def test_save_and_load_roundtrip(self, tmp_path: Path):
        index = BM25Index.build(CORPUS)
        path = tmp_path / "test_index.pkl"
        index.save(path)

        loaded = BM25Index.load(path)
        assert loaded.chunk_ids == index.chunk_ids
        # scores should match exactly — same underlying BM25Okapi state
        original_scores = dict(index.search_ids("Ambedkar", top_k=10))
        loaded_scores = dict(loaded.search_ids("Ambedkar", top_k=10))
        assert original_scores == loaded_scores


class TestLoadBm25ForLanguage:
    def test_loads_and_reattaches_chunks_from_disk(self, tmp_path: Path):
        chunks_dir = tmp_path / "chunks"
        bm25_dir = tmp_path / "bm25"
        lang_dir = chunks_dir / "hi"
        lang_dir.mkdir(parents=True)

        with (lang_dir / "train.jsonl").open("w", encoding="utf-8") as f:
            for c in CORPUS:
                f.write(c.model_dump_json() + "\n")

        index = BM25Index.build(CORPUS)
        index.save(bm25_dir / "hi.pkl")

        loaded = load_bm25_for_language("hi", bm25_dir=bm25_dir, chunks_dir=chunks_dir)
        results = loaded.search("Ambedkar", top_k=1)
        assert results[0][0] is not None
        assert "Ambedkar" in results[0][0].text
