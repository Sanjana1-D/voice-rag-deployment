"""
Pluggable text similarity for Strategy A (semantic chunking).

Default implementation is a dependency-free bag-of-words cosine similarity —
good enough to detect an obvious topic shift between adjacent sentences
without requiring a downloaded embedding model. Phase 3 wires in the real
multilingual embedding model (Section 5) as a drop-in replacement: anything
matching the `SimilarityFn` signature works, so `SemanticChunker` doesn't
need to change when that happens — see `set_similarity_fn` usage in
chunk_builder.py.

Tokenization walks Unicode categories directly rather than using `\\w+`
(see backend/retrieval/text_normalize.py for the full rationale — `\\w`
doesn't match the combining vowel signs most Indic scripts use, so a
regex-only tokenizer silently fragments words like "भारत" into "भ"+"रत").
This module and text_normalize.py intentionally each own their tokenizer
rather than sharing one: they serve different guarantees (a chunking
heuristic vs. BM25 index/query consistency) and are allowed to diverge,
but both need to get the basic word-boundary behavior right, so both were
fixed once the category-based approach was found to matter here.
"""
from __future__ import annotations

import math
import unicodedata
from collections import Counter
from typing import Callable

SimilarityFn = Callable[[str, str], float]

_WORD_CATEGORIES = ("L", "M", "N")


def _tokenize(text: str) -> Counter:
    normalized = unicodedata.normalize("NFC", text).lower()
    tokens: list[str] = []
    current: list[str] = []
    for ch in normalized:
        category = unicodedata.category(ch)
        if category[0] in _WORD_CATEGORIES or ch == "_":
            current.append(ch)
        else:
            if current:
                tokens.append("".join(current))
                current = []
    if current:
        tokens.append("".join(current))
    return Counter(tokens)


def bag_of_words_cosine_similarity(a: str, b: str) -> float:
    """Cosine similarity over raw token counts. Range [0, 1]. Unicode-aware
    (\\w+ matches Devanagari/Kannada/etc. word characters), so this works
    across the Indic scripts in the corpus, not just English."""
    va, vb = _tokenize(a), _tokenize(b)
    if not va or not vb:
        return 0.0

    shared = set(va) & set(vb)
    dot = sum(va[t] * vb[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in va.values()))
    norm_b = math.sqrt(sum(v * v for v in vb.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
