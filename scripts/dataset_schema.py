"""
Schema for ai4bharat/MSMARCO-XI records.

This mirrors the ACTUAL dataset structure as published on the dataset card
(https://huggingface.co/datasets/ai4bharat/MSMARCO-XI), inspected on
2026-08-14. Confirmed facts, cited so the manifest downstream can say where
this came from rather than assuming:

  - 14 language configs (one per target language), each with a `train` and
    `validation` split: as, bn, gu, hi, kn, ml, mr, ne, or, pa, sa, ta, te, ur.
  - Total across configs: 11,451,314 rows / 55.6 GB (train ~10.1M, validation
    ~1.37M per the default config view).
  - `load_dataset("ai4bharat/MSMARCO-XI", "<lang>", split="train"/"validation")`
    is the loading pattern — the dataset is NOT one flat multilingual table,
    it's one config per target language.

Per Section 3.1 of the product spec: this is the schema inspection required
before implementation, done against the dataset's public card. Row-level
statistics (duplicates, empty fields, language distribution actually
observed, malformed-record rate) still require running inspect_dataset.py
against the real downloaded files — that is a Phase 1 runtime step, not
something knowable from the schema alone, and PROGRESS.md tracks that it
has only been exercised here against a synthetic sample.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

SUPPORTED_LANGUAGES = {
    "as": "Assamese",
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "ne": "Nepali",
    "or": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}

SPLITS = ("train", "validation")


class TranslationMeta(BaseModel):
    model_name: str
    temperature: float
    max_tokens: int
    top_p: float
    frequency_penalty: float
    presence_penalty: float


class Passages(BaseModel):
    is_selected: list[int]
    English_passages: list[str]
    Translated_passages: list[str]

    @model_validator(mode="after")
    def lists_must_align(self) -> "Passages":
        lengths = {
            len(self.is_selected),
            len(self.English_passages),
            len(self.Translated_passages),
        }
        if len(lengths) > 1:
            raise ValueError(
                f"passages list-length mismatch: is_selected={len(self.is_selected)}, "
                f"English_passages={len(self.English_passages)}, "
                f"Translated_passages={len(self.Translated_passages)}"
            )
        return self

    @property
    def num_passages(self) -> int:
        return len(self.English_passages)

    @property
    def selected_indices(self) -> list[int]:
        return [i for i, flag in enumerate(self.is_selected) if flag == 1]


class MSMarcoXIRecord(BaseModel):
    """One row of one (language, split) config, as published."""

    source_lang: str
    target_lang: str
    meta: TranslationMeta
    query: str
    Answer: str
    query_id: int
    query_type: str
    passages: Passages
    Eng_Query: str
    Eng_Answer: str

    # Provenance we attach ourselves when reading files off disk — not part
    # of the upstream schema, but required for a reproducible manifest.
    _source_language_code: Optional[str] = None
    _source_split: Optional[str] = None

    @field_validator("target_lang")
    @classmethod
    def target_lang_has_script_tag(cls, v: str) -> str:
        if "_" not in v:
            raise ValueError(f"target_lang expected BCP-47-ish 'xxx_Yyyy' form, got {v!r}")
        return v


class RecordIssue(BaseModel):
    """One detected data-quality problem, for the inspection report."""

    query_id: Optional[int]
    line_number: int
    issue_type: str  # missing_field | malformed | empty_passage | duplicate_passage | unusually_long_passage
    detail: str
