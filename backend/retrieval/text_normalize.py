"""
Shared text normalization for lexical (BM25) retrieval.

Section 7.2 requires: "Normalize query text consistently with the
indexing pipeline." That's not a suggestion to be careful — it's a
correctness requirement: if `build_bm25_index.py` tokenizes chunk text one
way and query-time search tokenizes queries a different way, BM25's exact-
term matching (its whole reason for existing alongside dense retrieval)
silently degrades. So there is exactly one tokenizer function in this
codebase for BM25, imported by both sides — no second implementation to
drift out of sync.

Tokenization is done by walking Unicode categories directly rather than
Python's `\\w` regex class. This matters concretely for this corpus:
`\\w` does NOT match Unicode category Mc/Mn (spacing/nonspacing combining
marks) — which is exactly the category Devanagari, Kannada, Tamil,
Malayalam, Bengali, Gujarati, Odia, Telugu, and Punjabi dependent vowel
signs (matras) fall into. Using `\\w+` alone silently fragments words at
every matra (e.g. "भारत" -> ["भ", "रत"] instead of ["भारत"]) — confirmed
directly against Python's `unicodedata.category()` output, not assumed.
Grouping any run of Letter (L*), Mark (M*), or Number (N*) codepoints into
one token fixes this across every script in the corpus, not just Hindi.

NFC normalization matters for a related reason: the same word can arrive
as either precomposed or decomposed Unicode depending on the source
(translation model output vs. STT output vs. keyboard input), and those
would otherwise tokenize as different strings.
"""
from __future__ import annotations

import unicodedata

_WORD_CATEGORIES = ("L", "M", "N")  # Letter, Mark (incl. combining vowel signs), Number


def normalize_and_tokenize(text: str) -> list[str]:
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
    return tokens
