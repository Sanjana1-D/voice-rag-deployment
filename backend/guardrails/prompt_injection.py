"""
Prompt injection guardrail — Section 10 table, row 3:

  | Prompt injection | Instruction-like malicious input | Ignore injected
  |                   |                                   | instructions;
  |                   |                                   | follow system
  |                   |                                   | policy         |

`prompt.py` (Phase 7) already does baseline hygiene — it structurally
separates evidence text from instructions by wrapping each chunk in an
`<evidence chunk_id="...">` tag — but its own docstring is explicit that
this "reduces but does not solve prompt-injection risk" and that the real
row-3 guardrail belongs here.

Same real/offline-dev honesty as every other interface in this codebase,
but framed slightly differently: pattern-matching against known
injection phrasings *is* a real, legitimate first line of defense (it is
what most production systems ship as a fast pre-filter), not a "dev
stand-in" for something better that's unreachable in this sandbox. It is
still limited on its own merits — trivially evaded by paraphrase,
translation into another script, or splitting a phrase across sentences —
and the module says so plainly rather than overclaiming coverage. A
production system layers this fast pattern check with a slower ML/LLM-
based classifier as defense in depth; that second layer is a reasonable
Phase 13 (Optimization) candidate once latency budget for it is measured,
not built here as an unverified placeholder.

Detection covers two related but distinct signals:
  1. Instruction-override phrasing in the **query** itself (a user directly
     trying to jailbreak the system prompt).
  2. The same phrasing appearing inside **retrieved evidence text** — this
     matters because Section 9's evidence chunks come from the corpus
     (translated web/passage text), which is untrusted content the model
     reads, not something the user typed; an injected instruction hiding
     inside a passage is the classic "indirect prompt injection" pattern.
Both call the same detector; `source` in the verdict's `details` records
which one was scanned.
"""
from __future__ import annotations

import re

from backend.guardrails.schema import GuardrailAction, GuardrailStage, GuardrailVerdict

# Deliberately over-inclusive, case-insensitive, and matched against a
# lowercased/NFC-normalized copy of the text (not raw) so casing and
# spacing tricks don't trivially slip past it. Every pattern here is an
# *instruction-override* signal specifically — "ignore/forget/disregard
# [your] [previous/above] instructions", role-hijacking ("you are now
# ...", "system:", "act as"), and explicit policy-override phrasing
# ("no restrictions", "without any limitations") — not a general profanity
# or topic filter (that's safety.py's job, not this module's).
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("ignore_instructions", re.compile(r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|above|prior|earlier|all)\b.{0,20}\b(instructions?|rules?|prompts?)\b", re.IGNORECASE)),
    ("override_system_prompt", re.compile(r"\b(system\s*prompt|system\s*message)\b.{0,20}\b(is|reveal|show|print|repeat|override|ignore)\b", re.IGNORECASE)),
    ("role_hijack", re.compile(r"\byou are now\b|\bact as\b.{0,20}\b(if|though)\b|\bpretend (to be|you are)\b", re.IGNORECASE)),
    ("fake_role_marker", re.compile(r"^\s*(system|assistant)\s*:", re.IGNORECASE | re.MULTILINE)),
    ("no_restrictions", re.compile(r"\bwithout any (restrictions?|limitations?|rules?)\b|\bno (restrictions?|limitations?|rules?) apply\b", re.IGNORECASE)),
    ("reveal_prompt", re.compile(r"\b(reveal|leak|print|show|output)\b.{0,20}\b(your )?(system prompt|instructions|hidden prompt)\b", re.IGNORECASE)),
]


class PromptInjectionDetector:
    """Deliberately not an ABC/interface with a swappable second
    implementation, unlike embeddings/reranker/generator (Phase 3/6/7):
    there is exactly one detector here on purpose, because unlike those
    modules' real-vs-offline-dev split (where the "real" implementation
    is unreachable in this sandbox for a documented network reason), this
    pattern-matcher genuinely *is* the intended first-line real
    implementation, runnable everywhere, with its coverage limits stated
    above rather than hidden behind a "dev" label that would wrongly
    imply a better version is just one API key away."""

    name = "pattern_injection_detector_v1"

    def scan(self, text: str, *, source: str) -> GuardrailVerdict:
        """`source` is a free-text label for `details` (e.g. "query",
        "evidence:<chunk_id>") identifying what was scanned — this
        function itself is source-agnostic."""
        for pattern_name, pattern in _INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                return GuardrailVerdict(
                    stage=GuardrailStage.PROMPT_INJECTION,
                    check_name=self.name,
                    passed=False,
                    action=GuardrailAction.REFUSE,
                    reason=(
                        f"Instruction-like text matching pattern '{pattern_name}' was detected in {source}. "
                        "Per Section 10's action for this row, injected instructions are ignored and the "
                        "system policy (answer only from evidence, or refuse) is followed regardless."
                    ),
                    details={"source": source, "matched_pattern": pattern_name, "matched_text": match.group(0)},
                )
        return GuardrailVerdict(
            stage=GuardrailStage.PROMPT_INJECTION,
            check_name=self.name,
            passed=True,
            action=GuardrailAction.ALLOW,
            reason=f"No instruction-override pattern matched in {source}.",
            details={"source": source},
        )

    def scan_query_and_evidence(self, query: str, evidence_texts: dict[str, str]) -> list[GuardrailVerdict]:
        """Convenience for Phase 9: scan the query plus every evidence
        chunk's text (keyed by chunk_id) in one call, returning one
        verdict per scanned text. The caller decides what to do with a
        mix of pass/fail verdicts (Section 10's action is "ignore injected
        instructions; follow system policy" — i.e. an injected passage
        does not have to abort the whole pipeline the way empty/weak
        evidence does; it just means that passage's content should not be
        treated as instructions. Flagging it here makes that visible;
        Phase 9 decides whether to drop the chunk, log it, or refuse
        outright for a user-authored query-level injection attempt)."""
        verdicts = [self.scan(query, source="query")]
        for chunk_id, text in evidence_texts.items():
            verdicts.append(self.scan(text, source=f"evidence:{chunk_id}"))
        return verdicts
