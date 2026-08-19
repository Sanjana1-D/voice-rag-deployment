"""
Unit tests for the dataset pipeline (Phase 1).

Run: pytest tests/test_dataset_pipeline.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from dataset_schema import MSMarcoXIRecord, Passages  # noqa: E402
import inspect_dataset as insp  # noqa: E402


def valid_record(query_id: int = 1, passages: list[str] | None = None) -> dict:
    passages = passages if passages is not None else ["passage one text", "passage two text"]
    return {
        "source_lang": "eng_Latn",
        "target_lang": "hin_Deva",
        "meta": {
            "model_name": "test-model",
            "temperature": 0.0,
            "max_tokens": 100,
            "top_p": 1.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
        },
        "query": "test query",
        "Answer": "test answer",
        "query_id": query_id,
        "query_type": "DESCRIPTION",
        "passages": {
            "is_selected": [1] + [0] * (len(passages) - 1),
            "English_passages": passages,
            "Translated_passages": [f"[hi] {p}" for p in passages],
        },
        "Eng_Query": "test query",
        "Eng_Answer": "test answer",
    }


class TestSchema:
    def test_valid_record_parses(self):
        record = MSMarcoXIRecord.model_validate(valid_record())
        assert record.query_id == 1
        assert record.passages.num_passages == 2
        assert record.passages.selected_indices == [0]

    def test_mismatched_passage_lists_rejected(self):
        bad = valid_record()
        bad["passages"]["is_selected"] = [1, 0, 0]  # length 3 vs 2 passages
        with pytest.raises(ValidationError):
            MSMarcoXIRecord.model_validate(bad)

    def test_missing_required_field_rejected(self):
        bad = valid_record()
        del bad["query_id"]
        with pytest.raises(ValidationError):
            MSMarcoXIRecord.model_validate(bad)

    def test_target_lang_must_have_script_tag(self):
        bad = valid_record()
        bad["target_lang"] = "hindi"  # missing the _Deva-style script suffix
        with pytest.raises(ValidationError):
            MSMarcoXIRecord.model_validate(bad)

    def test_passages_model_standalone(self):
        p = Passages(is_selected=[1, 0], English_passages=["a", "b"], Translated_passages=["x", "y"])
        assert p.num_passages == 2
        assert p.selected_indices == [0]


class TestInspectDataset:
    def test_detects_malformed_json_line(self, tmp_path: Path):
        lang_dir = tmp_path / "hi"
        lang_dir.mkdir()
        f = lang_dir / "train.jsonl"
        f.write_text(json.dumps(valid_record(1)) + "\n" + "{not valid json" + "\n", encoding="utf-8")

        report = insp.inspect_file("hi", "train", f, seen_passage_hashes={})
        assert report["row_count"] == 2
        assert report["valid_record_count"] == 1
        assert report["issue_count"] == 1
        assert report["issues_sample"][0]["issue_type"] == "malformed"

    def test_detects_duplicate_passage_sets_across_records(self, tmp_path: Path):
        lang_dir = tmp_path / "hi"
        lang_dir.mkdir()
        f = lang_dir / "train.jsonl"
        shared_passages = ["identical passage text", "another shared passage"]
        rows = [valid_record(1, shared_passages), valid_record(2, shared_passages)]
        f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        report = insp.inspect_file("hi", "train", f, seen_passage_hashes={})
        dup_issues = [i for i in report["issues_sample"] if i["issue_type"] == "duplicate_passage"]
        assert len(dup_issues) == 1
        assert dup_issues[0]["query_id"] == 2

    def test_detects_empty_passage(self, tmp_path: Path):
        lang_dir = tmp_path / "hi"
        lang_dir.mkdir()
        f = lang_dir / "train.jsonl"
        f.write_text(json.dumps(valid_record(1, ["real passage", ""])), encoding="utf-8")

        report = insp.inspect_file("hi", "train", f, seen_passage_hashes={})
        empty_issues = [i for i in report["issues_sample"] if i["issue_type"] == "empty_passage"]
        assert len(empty_issues) == 1

    def test_detects_unusually_long_passage(self, tmp_path: Path):
        lang_dir = tmp_path / "hi"
        lang_dir.mkdir()
        f = lang_dir / "train.jsonl"
        long_text = "x" * (insp.LONG_PASSAGE_CHAR_THRESHOLD + 1)
        f.write_text(json.dumps(valid_record(1, ["normal passage", long_text])), encoding="utf-8")

        report = insp.inspect_file("hi", "train", f, seen_passage_hashes={})
        long_issues = [i for i in report["issues_sample"] if i["issue_type"] == "unusually_long_passage"]
        assert len(long_issues) == 1

    def test_discover_files_finds_all_language_splits(self, tmp_path: Path):
        for lang in ("hi", "kn"):
            d = tmp_path / lang
            d.mkdir()
            (d / "train.jsonl").write_text(json.dumps(valid_record(1)), encoding="utf-8")
            (d / "validation.jsonl").write_text(json.dumps(valid_record(2)), encoding="utf-8")

        files = insp.discover_files(tmp_path)
        assert len(files) == 4
        assert {(lang, split) for lang, split, _ in files} == {
            ("hi", "train"), ("hi", "validation"), ("kn", "train"), ("kn", "validation"),
        }
