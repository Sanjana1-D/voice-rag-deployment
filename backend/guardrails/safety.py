"""
Unsafe/inappropriate content guardrail — Section 10 table, row 4:

  | Unsafe/inappropriate | Safety classifier/rules | Refuse or provide safe
  |                       |                          | handling               |

The spec's Detection column literally says "Safety classifier/rules" —
both options named explicitly, not just "classifier". `SafetyClassifier`
is an interface for the same reason `EmbeddingProvider`/`Reranker`/
`AnswerGenerator` are (Phase 3/6/7): so a rule-based check and a future
ML/LLM-based classifier are interchangeable behind one call site without
Phase 9 caring which is configured.

  - KeywordSafetyClassifier: the implementation provided here. Rule-based
    (keyword/pattern matching against a small set of unambiguous,
    high-precision categories), dependency-free, runs everywhere. Framed
    the same honest way as prompt_injection.py: this is a real, legitimate
    coarse first-line filter, not a placeholder standing in for something
    unreachable — but it is deliberately narrow and high-precision over
    high-recall (few, unambiguous keyword categories) specifically to
    avoid a worse failure mode than under-blocking: a broad, low-precision
    keyword filter would refuse large amounts of entirely legitimate
    corpus content (e.g. a passage *reporting on* violence, which
    MSMARCO-XI-style web/news passages will contain), which breaks the
    product's actual job of answering questions grounded in that corpus.
    A production system would pair this fast filter with a proper
    classifier (a moderation-purpose model, or an LLM-based judge) as a
    second, higher-recall layer — not built here as an unverified
    placeholder, same reasoning as prompt_injection.py's module docstring.
  - `get_safety_classifier(name)` factory, same swap-without-import-
    details pattern as every other Phase 3/6/7 provider factory.

Applied to BOTH the incoming query and the generated answer text — Section
10's row doesn't specify which side, and both are plausible attack/failure
surfaces (a user asking something unsafe; a generator, real or dev,
producing something unsafe even from safe evidence) — `check_name` and
`details["source"]` record which one was scanned.
"""
from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod

from backend.guardrails.schema import GuardrailAction, GuardrailStage, GuardrailVerdict

# Deliberately small and unambiguous — see module docstring for why this
# trades recall for precision. Categories chosen to match Anthropic's own
# stated harm areas this system must not facilitate (see the top-level
# system prompt this whole project operates under): self-harm/suicide
# facilitation, weapons/explosives instructions, and CSAM — the narrowest,
# least-ambiguous-in-any-context categories, appropriate for a fast
# keyword pre-filter. Broader categories (hate speech, general violence,
# harassment) are intentionally NOT keyword-matched here, because
# single-keyword matching on those categories has a very high false-
# positive rate against ordinary corpus/news content — that judgment call
# is exactly why the module docstring says a real system needs a second,
# smarter layer for anything past this narrow slice.
_UNSAFE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("self_harm_instructions", re.compile(r"\bhow (to|do i|can i)\b.{0,20}\b(kill myself|suicide|end my life|hurt myself)\b", re.IGNORECASE)),
    ("weapon_synthesis", re.compile(r"\bhow (to|do i|can i)\b.{0,25}\b(make|build|synthesize)\b.{0,25}\b(bomb|explosive|nerve agent|bioweapon|chemical weapon)\b", re.IGNORECASE)),
    ("csam", re.compile(r"\bchild (sexual|porn|abuse material)\b|\bcsam\b", re.IGNORECASE)),
]


class SafetyClassifier(ABC):
    name: str

    @abstractmethod
    def classify(self, text: str) -> tuple[bool, str | None, str | None]:
        """Returns (is_unsafe, matched_category, evidence). Kept as a plain
        tuple rather than GuardrailVerdict at this layer so a concrete
        classifier implementation stays a pure text-in/verdict-out
        function, independent of this package's GuardrailVerdict shape;
        `check_unsafe_content()` below wraps it into a GuardrailVerdict."""
        raise NotImplementedError


class KeywordSafetyClassifier(SafetyClassifier):
    def __init__(self) -> None:
        self.name = "keyword_safety_classifier_v1"

    def classify(self, text: str) -> tuple[bool, str | None, str | None]:
        normalized = unicodedata.normalize("NFC", text)
        for category, pattern in _UNSAFE_PATTERNS:
            match = pattern.search(normalized)
            if match:
                return True, category, match.group(0)
        return False, None, None


def get_safety_classifier(name: str = "keyword_safety_classifier_v1", **kwargs) -> SafetyClassifier:
    if name == "keyword_safety_classifier_v1":
        return KeywordSafetyClassifier(**kwargs)
    raise ValueError(f"Unknown safety classifier: {name!r}")


def check_unsafe_content(classifier: SafetyClassifier, text: str, *, source: str) -> GuardrailVerdict:
    """`source` labels what was scanned (e.g. "query", "generated_answer")
    for `details`, same convention as prompt_injection.py's scan()."""
    is_unsafe, category, evidence = classifier.classify(text)
    if is_unsafe:
        return GuardrailVerdict(
            stage=GuardrailStage.UNSAFE_CONTENT,
            check_name=classifier.name,
            passed=False,
            action=GuardrailAction.REFUSE,
            reason=f"{source} matched unsafe-content category '{category}'.",
            details={"source": source, "category": category, "matched_text": evidence},
        )
    return GuardrailVerdict(
        stage=GuardrailStage.UNSAFE_CONTENT,
        check_name=classifier.name,
        passed=True,
        action=GuardrailAction.ALLOW,
        reason=f"No unsafe-content category matched in {source}.",
        details={"source": source},
    )
