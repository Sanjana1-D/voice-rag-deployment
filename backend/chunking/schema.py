"""
Chunk schema — Section 6.5 of the spec, adapted to what MSMARCO-XI actually
provides (see docs/DATASET_SCHEMA.md). The spec's example metadata has
`title` and `url` fields; the real dataset has neither at the passage level,
so those fields are kept (for forward-compatibility / a future corpus that
does have them) but are explicitly `None` here rather than fabricated.

`passage_id` and `chunk_id` don't exist upstream either — MSMARCO-XI has no
passage-level ID, only a query_id with a list of passages under it — so we
construct deterministic ones so every chunk is traceable back to
(language, query_id, passage_index), per Section 6.3's traceability
requirement.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ChunkStrategy(str, Enum):
    SEMANTIC = "semantic"
    SENTENCE_WINDOW = "sentence_window"
    METADATA_AWARE = "metadata_aware"
    MULTI_SCALE = "multi_scale"


class ChunkScale(str, Enum):
    """Only populated for MULTI_SCALE chunks (Strategy D)."""
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


def make_passage_id(language: str, query_id: int, passage_index: int) -> str:
    return f"{language}:{query_id}:{passage_index}"


def make_chunk_id(passage_id: str, strategy: ChunkStrategy, position: int) -> str:
    return f"{passage_id}:{strategy.value}:{position}"


def make_scaled_chunk_id(passage_id: str, strategy: ChunkStrategy, scale: ChunkScale, position: int) -> str:
    return f"{passage_id}:{strategy.value}:{scale.value}:{position}"


class ChunkMetadata(BaseModel):
    chunk_id: str
    passage_id: str
    language: str  # 2-letter code, e.g. "hi", "kn" — matches data/raw/<language>/
    target_lang: str  # e.g. "hin_Deva" — script-tagged, straight from the record
    title: Optional[str] = None  # not present in MSMARCO-XI; kept for schema forward-compat
    url: Optional[str] = None  # not present in MSMARCO-XI; kept for schema forward-compat
    chunk_strategy: ChunkStrategy
    chunk_position: int  # position of this chunk within its passage, for this strategy
    scale: Optional[ChunkScale] = None  # Strategy D only

    # Extra fields beyond the spec's minimal example (Section 6.5 says the
    # schema "can be expanded after implementation") — needed for
    # traceability and for retrieval evaluation using is_selected as the
    # relevance label (Section 12.1).
    query_id: int
    query_type: str
    is_selected_passage: bool  # was this the passage marked relevant to its query?
    source_field: str = Field(description="'Translated_passages' or 'English_passages'")
    char_start: int  # offset into the source passage text this chunk starts at
    char_end: int


class Chunk(BaseModel):
    metadata: ChunkMetadata
    text: str
