"""
Unit tests for chunking (Phase 2) — boundaries and metadata preservation,
per Section 20's testing requirement.

Run: pytest tests/test_chunking.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.chunking.chunk_builder import build_chunks_for_record  # noqa: E402
from backend.chunking.schema import ChunkScale, ChunkStrategy, make_passage_id  # noqa: E402
from backend.chunking.sentence_split import split_sentences  # noqa: E402
from backend.chunking.similarity import bag_of_words_cosine_similarity  # noqa: E402
from backend.chunking.strategy_metadata_aware import MetadataAwareChunker  # noqa: E402
from backend.chunking.strategy_multiscale import MultiScaleChunker  # noqa: E402
from backend.chunking.strategy_semantic import SemanticChunker  # noqa: E402
from backend.chunking.strategy_sentence_window import SentenceWindowChunker  # noqa: E402


COMMON_KWARGS = dict(
    passage_id="hi:1:0",
    language="hi",
    target_lang="hin_Deva",
    query_id=1,
    query_type="DESCRIPTION",
    is_selected_passage=True,
    source_field="Translated_passages",
)


def make_record(passages: list[str], is_selected: list[int] | None = None, query_id: int = 1) -> dict:
    is_selected = is_selected if is_selected is not None else [1] + [0] * (len(passages) - 1)
    return {
        "query_id": query_id,
        "query_type": "DESCRIPTION",
        "target_lang": "hin_Deva",
        "passages": {
            "is_selected": is_selected,
            "English_passages": passages,
            "Translated_passages": passages,
        },
    }


class TestSentenceSplit:
    def test_basic_english(self):
        sentences = split_sentences("The sky is blue. Water is wet.")
        assert sentences == ["The sky is blue.", "Water is wet."]

    def test_does_not_split_on_initials(self):
        sentences = split_sentences("Drafted by B. R. Ambedkar. He led the committee.")
        assert sentences == ["Drafted by B. R. Ambedkar.", "He led the committee."]

    def test_does_not_split_on_known_abbreviation(self):
        sentences = split_sentences("Ask Dr. Rao about it. He knows best.")
        assert sentences == ["Ask Dr. Rao about it.", "He knows best."]

    def test_splits_on_devanagari_danda(self):
        sentences = split_sentences("भारत की राजधानी नई दिल्ली है। यह एक बड़ा शहर है।")
        assert len(sentences) == 2

    def test_empty_text_returns_empty_list(self):
        assert split_sentences("") == []
        assert split_sentences("   ") == []

    def test_no_terminator_returns_whole_text_as_one_sentence(self):
        assert split_sentences("no punctuation here") == ["no punctuation here"]

    def test_known_tradeoff_single_letter_enumeration_not_split(self):
        # The single-letter-initial guard that correctly keeps "B. R. Ambedkar."
        # together also swallows single-letter list enumerations like "A. B. C."
        # into one sentence. Real MSMARCO-XI passages contain name-initials far
        # more often than letter-enumerations, so this tradeoff is intentional —
        # documented here so it doesn't look like an unnoticed bug later.
        assert split_sentences("A. B. C.") == ["A. B. C."]

    def test_never_drops_characters(self):
        text = "First sentence. Second sentence! Third one? Fourth."
        sentences = split_sentences(text)
        # every word in the original should appear somewhere in the joined output
        assert set(text.replace(".", "").replace("!", "").replace("?", "").split()) <= set(
            " ".join(sentences).replace(".", "").replace("!", "").replace("?", "").split()
        )


class TestSimilarity:
    def test_identical_text_is_maximally_similar(self):
        assert bag_of_words_cosine_similarity("the cat sat", "the cat sat") == pytest_approx(1.0)

    def test_unrelated_text_is_low_similarity(self):
        sim = bag_of_words_cosine_similarity("India capital New Delhi", "banana fruit yellow peel")
        assert sim < 0.1

    def test_empty_string_gives_zero(self):
        assert bag_of_words_cosine_similarity("", "something") == 0.0

    def test_devanagari_words_not_fragmented_by_combining_vowel_signs(self):
        # Regression test: Python's \w does not match Unicode category
        # Mc/Mn (combining vowel signs / matras), so a naive \w+ tokenizer
        # silently splits "भारत" into "भ" + "रत". Confirmed against
        # unicodedata.category() directly during Phase 4 development, then
        # fixed here too since this module has the same tokenizer shape.
        from backend.chunking.similarity import _tokenize

        tokens = _tokenize("भारत की राजधानी")
        assert "भारत" in tokens
        assert "भ" not in tokens  # would indicate fragmentation


def pytest_approx(value, tol=1e-9):
    class _Approx:
        def __eq__(self, other):
            return abs(other - value) < tol
    return _Approx()


class TestSemanticChunker:
    def test_never_splits_a_sentence_mid_way(self):
        chunker = SemanticChunker(similarity_threshold=1.1)  # force a new chunk per sentence
        text = "The capital of India is New Delhi. It is a large city."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        for c in chunks:
            assert c.text in split_sentences(text) or c.text == text

    def test_topic_shift_creates_new_chunk(self):
        chunker = SemanticChunker(similarity_threshold=0.9)  # very strict -> most shifts trigger a split
        text = "India has 28 states. The Ganges river is sacred."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        assert len(chunks) >= 2

    def test_metadata_preserved_across_chunks(self):
        chunker = SemanticChunker()
        text = "Sentence one here. Sentence two here. Sentence three here."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        for c in chunks:
            assert c.metadata.language == "hi"
            assert c.metadata.query_id == 1
            assert c.metadata.is_selected_passage is True
            assert c.metadata.chunk_strategy == ChunkStrategy.SEMANTIC

    def test_empty_text_produces_no_chunks(self):
        chunker = SemanticChunker()
        assert chunker.chunk("", **COMMON_KWARGS) == []


class TestSentenceWindowChunker:
    def test_window_zero_equals_single_sentence(self):
        chunker = SentenceWindowChunker(window=0)
        text = "One. Two. Three."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        assert [c.text for c in chunks] == ["One.", "Two.", "Three."]

    def test_window_one_includes_neighbors(self):
        chunker = SentenceWindowChunker(window=1)
        text = "One. Two. Three."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        assert len(chunks) == 3
        # middle chunk should include all three sentences (target ± 1)
        assert "One." in chunks[1].text and "Two." in chunks[1].text and "Three." in chunks[1].text
        # first chunk has no left neighbor -> only target + right
        assert "One." in chunks[0].text and "Two." in chunks[0].text
        assert "Three." not in chunks[0].text

    def test_one_chunk_per_sentence(self):
        chunker = SentenceWindowChunker(window=2)
        text = "Apple is red. Banana is yellow. Cherry is small. Date is sweet. Elder is old."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        assert len(chunks) == 5  # one window per target sentence, regardless of window size

    def test_rejects_negative_window(self):
        import pytest
        with pytest.raises(ValueError):
            SentenceWindowChunker(window=-1)


class TestMetadataAwareChunker:
    def test_produces_exactly_one_chunk_for_whole_passage(self):
        chunker = MetadataAwareChunker()
        text = "Sentence one. Sentence two. Sentence three."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].metadata.chunk_strategy == ChunkStrategy.METADATA_AWARE

    def test_all_metadata_fields_populated(self):
        chunker = MetadataAwareChunker()
        chunks = chunker.chunk("Some passage text.", **COMMON_KWARGS)
        m = chunks[0].metadata
        assert m.passage_id == "hi:1:0"
        assert m.language == "hi"
        assert m.target_lang == "hin_Deva"
        assert m.query_id == 1
        assert m.query_type == "DESCRIPTION"
        assert m.is_selected_passage is True
        assert m.source_field == "Translated_passages"

    def test_empty_text_produces_no_chunks(self):
        chunker = MetadataAwareChunker()
        assert chunker.chunk("   ", **COMMON_KWARGS) == []


class TestMultiScaleChunker:
    def test_produces_all_three_scales(self):
        chunker = MultiScaleChunker()
        text = "First fact here. Second fact here. Third fact here."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        scales_present = {c.metadata.scale for c in chunks}
        assert scales_present == {ChunkScale.SMALL, ChunkScale.MEDIUM, ChunkScale.LARGE}

    def test_small_scale_is_one_chunk_per_sentence(self):
        chunker = MultiScaleChunker()
        text = "One. Two. Three."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        small_chunks = [c for c in chunks if c.metadata.scale == ChunkScale.SMALL]
        assert len(small_chunks) == 3

    def test_large_scale_is_whole_passage(self):
        chunker = MultiScaleChunker()
        text = "One. Two. Three."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        large_chunks = [c for c in chunks if c.metadata.scale == ChunkScale.LARGE]
        assert len(large_chunks) == 1
        assert large_chunks[0].text == text

    def test_chunk_ids_unique_across_scales(self):
        chunker = MultiScaleChunker()
        text = "One. Two. Three."
        chunks = chunker.chunk(text, **COMMON_KWARGS)
        ids = [c.metadata.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))  # no collisions between small[0]/medium[0]/large[0]

    def test_empty_text_produces_no_chunks(self):
        chunker = MultiScaleChunker()
        assert chunker.chunk("", **COMMON_KWARGS) == []


class TestChunkBuilder:
    def test_builds_chunks_from_all_four_strategies(self):
        record = make_record(["The capital of India is New Delhi. It is a large city.", "An unrelated distractor passage."])
        chunks = build_chunks_for_record(record, language="hi")
        strategies_present = {c.metadata.chunk_strategy for c in chunks}
        assert strategies_present == {
            ChunkStrategy.SEMANTIC,
            ChunkStrategy.SENTENCE_WINDOW,
            ChunkStrategy.METADATA_AWARE,
            ChunkStrategy.MULTI_SCALE,
        }

    def test_skips_empty_passages(self):
        record = make_record(["Valid passage text here.", "", "   "])
        chunks = build_chunks_for_record(record, language="hi")
        # only passage_index 0 should have produced chunks
        passage_indices = {c.metadata.passage_id.split(":")[2] for c in chunks}
        assert passage_indices == {"0"}

    def test_is_selected_flag_propagates_correctly(self):
        record = make_record(["Selected passage.", "Not selected passage."], is_selected=[1, 0])
        chunks = build_chunks_for_record(record, language="hi")
        for c in chunks:
            passage_idx = int(c.metadata.passage_id.split(":")[2])
            expected = passage_idx == 0
            assert c.metadata.is_selected_passage == expected

    def test_every_chunk_traceable_to_passage_id(self):
        record = make_record(["Some passage content for traceability."])
        chunks = build_chunks_for_record(record, language="kn")
        expected_passage_id = make_passage_id("kn", record["query_id"], 0)
        for c in chunks:
            assert c.metadata.passage_id == expected_passage_id
            assert c.metadata.chunk_id.startswith(expected_passage_id + ":")

    def test_source_field_selectable(self):
        record = {
            "query_id": 5,
            "query_type": "NUMERIC",
            "target_lang": "hin_Deva",
            "passages": {
                "is_selected": [1],
                "English_passages": ["english text here."],
                "Translated_passages": ["translated text here."],
            },
        }
        eng_chunks = build_chunks_for_record(record, language="hi", source_field="English_passages")
        trans_chunks = build_chunks_for_record(record, language="hi", source_field="Translated_passages")
        assert any("english" in c.text for c in eng_chunks)
        assert any("translated" in c.text for c in trans_chunks)
