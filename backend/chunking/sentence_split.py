"""
Lightweight, dependency-free sentence splitting across English + the Indic
scripts used in MSMARCO-XI.

Deliberately regex-based rather than a downloaded tokenizer model (e.g.
NLTK punkt, spaCy): chunking is an offline batch step per Section 3.2, but
this environment can't reliably fetch model/data files from outside the
package registries it's allowed to reach, and a working, testable splitter
that ships with the repo is more reproducible than one that silently
degrades if a download is unavailable. If a team member has network access
and wants higher-quality boundaries later (handling abbreviations, etc.),
swap the implementation behind `split_sentences` — every caller in
chunking/ goes through this one function.
"""
from __future__ import annotations

import re

# Sentence terminators: Latin ./!/?, Devanagari-family danda ।and double
# danda ॥ (used by Hindi, Marathi, Nepali, Sanskrit among others), and the
# Urdu full stop ۔. Bengali/Assamese/Gujarati/Kannada/Malayalam/Odia/
# Punjabi/Tamil/Telugu in this dataset are translated by an MT model that
# in practice still emits ASCII punctuation fairly often, so we keep the
# Latin terminators active for every language rather than switching per
# script.
_SENTENCE_END = re.compile(r"([.!?।॥۔])(?:\s+|$)")

# Common English abbreviations that should NOT end a sentence on their own.
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e", "st", "no"}


def split_sentences(text: str) -> list[str]:
    """Split text into sentences. Never splits mid-word; collapses whitespace."""
    text = text.strip()
    if not text:
        return []

    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end(1)
        candidate = text[start:end].strip()
        if not candidate:
            continue

        # Abbreviation guard: only applies to '.' — if the token right
        # before the period is a known abbreviation, or is a single-letter
        # initial (e.g. "B." in "B. R. Ambedkar"), don't treat this as a
        # sentence boundary; keep accumulating.
        if match.group(1) == "." :
            preceding = candidate.rsplit(" ", 1)[-1][:-1].lower().strip(".")
            if preceding in _ABBREVIATIONS or (len(preceding) == 1 and preceding.isalpha()):
                continue

        sentences.append(candidate)
        start = match.end()

    tail = text[start:].strip()
    if tail:
        sentences.append(tail)

    return sentences if sentences else [text]
