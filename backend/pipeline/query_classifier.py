"""
Query classification — Section 4.1's `classify_query()` orchestrator
stage ("Language + intent routing" in Section 13.2's execution diagram).

Classifies into MSMARCO-XI's own real query_type categories
(`docs/DATASET_SCHEMA.md`, Phase 1: "e.g. DESCRIPTION, NUMERIC, ENTITY,
PERSON, LOCATION" — the same field already stored on every chunk's
metadata since Phase 2), not an invented taxonomy — so this stage's output
is directly comparable to the dataset's own ground-truth query_type
field, which matters for Section 12's evaluation benchmark (a natural
stratifier: "how does answer quality vary by query_type" is a real,
askable question once this label exists on the request path too, not
just on the corpus side).

Same honest framing as `prompt_injection.py`'s and `safety.py`'s rule-
based checks: this is a real, legitimate first-pass heuristic (surface
interrogative-word patterns are a genuinely informative signal for this
task), not a placeholder standing in for an unreachable ML classifier.
It is deliberately coarse and English/Hindi-interrogative-pattern-
oriented (the two languages with real, non-placeholder translated text
in this sandbox's synthetic sample — see PROGRESS.md's Known sandbox
constraints) and will under-classify other scripts to DESCRIPTION (the
safest default: MSMARCO-XI's most populous category by construction,
since it's the catch-all for "explain/describe" style queries). A
production system would extend pattern coverage per-language or swap in
a small trained classifier; not built here as an unverified placeholder.

This stage is currently informational only — Phase 9 records the guess on
`PipelineResponse.query_type` for logging/eval, it does not yet change
retrieval or generation behavior. Query-type-conditioned retrieval tuning
(e.g. different top_k or reranking weight for NUMERIC vs DESCRIPTION
queries) is a reasonable Phase 13 (Optimization) candidate once Section
12's benchmark shows whether query_type actually correlates with answer
quality in this system — not assumed here without that evidence.
"""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Order matters: more specific patterns first, DESCRIPTION last as the catch-all.
    ("NUMERIC", re.compile(r"\bhow (many|much|old|long|tall|far|fast)\b|\bwhat (year|percentage|percent|number)\b|\bकितन[ेाी]\b", re.IGNORECASE)),
    ("PERSON", re.compile(r"\bwho (is|was|are|were|wrote|invented|discovered|founded|directed|composed)\b|\bकिसने\b|\bकौन\b", re.IGNORECASE)),
    ("LOCATION", re.compile(r"\bwhere (is|was|are|were|can|do|did)\b|\bwhich (country|city|state|place|region)\b|\bकहाँ\b", re.IGNORECASE)),
    ("ENTITY", re.compile(r"\bwhat is (the name of|the)\b.{0,30}\b(called|named)\b|\bwhich (company|organization|product|movie|book)\b", re.IGNORECASE)),
]

_DEFAULT_QUERY_TYPE = "DESCRIPTION"


def classify_query(query_text: str) -> str:
    """Returns one of MSMARCO-XI's real query_type strings: NUMERIC,
    PERSON, LOCATION, ENTITY, or the DESCRIPTION default. See module
    docstring for what this heuristic can and cannot reliably detect."""
    for query_type, pattern in _PATTERNS:
        if pattern.search(query_text):
            return query_type
    return _DEFAULT_QUERY_TYPE
