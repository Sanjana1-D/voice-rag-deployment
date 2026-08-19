"""
Structured Generation Contract — Section 9.1.

The spec's example schema:

    {
      "answer": "...",
      "language": "...",
      "confidence": 0.0,
      "grounded": true,
      "should_answer": true,
      "sources": ["chunk_id_1", "chunk_id_2"]
    }

Section 9.1 explicitly says "the actual schema can be expanded after
implementation. The important principle is that the model response is
validated rather than treated as arbitrary text." Fields added here beyond
the spec's minimal example, and why:

  - generator: str — provenance tag, same pattern as EmbeddingProvider.name
    (Phase 3) / Reranker.name (Phase 6), so a GeneratedAnswer can always be
    traced to which concrete generator produced it (real LLM vs. offline
    dev stand-in) — Section 26: "Do not claim features or metrics that have
    not been tested."
  - latency_ms: float | None — Section 11.1 explicitly lists `generation_ms`
    as a pipeline stage to instrument. Capturing it on the answer object
    itself means Phase 9's harness doesn't have to re-time this stage.
  - evidence_chunk_ids: list[str] — the *full* set of chunk_ids the
    generator was given as candidate evidence, not just the ones it chose
    to cite. This lets `sources` be checked as a genuine subset of what was
    actually available (Section 26: "Make every answer traceable to source
    chunks") instead of being trusted blindly — see the validators below.

Two integrity checks are enforced at construction time, not left to the
caller to remember:
  1. Every id in `sources` must appear in `evidence_chunk_ids` — a
     generator (real or dev) cannot cite a passage it wasn't given.
  2. If `should_answer` is true, `answer` and `sources` must be non-empty —
     an answer that claims to answer must actually say something and cite
     something.

This is deliberately narrower than Section 10's guardrails: it is a
structural sanity check on the generator's own output, not a claim/evidence
semantic verification (that independent check is Section 10.1's
verify_grounding() stage — Phase 8).
"""
from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class GeneratedAnswer(BaseModel):
    answer: str
    language: str
    confidence: float = Field(ge=0.0, le=1.0)
    grounded: bool
    should_answer: bool
    sources: list[str] = Field(default_factory=list)

    # Extended beyond the spec's minimal example — see module docstring.
    generator: str
    latency_ms: float | None = None
    evidence_chunk_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sources_are_subset_of_evidence(self) -> "GeneratedAnswer":
        unknown = [s for s in self.sources if s not in self.evidence_chunk_ids]
        if unknown:
            raise ValueError(
                f"sources cites chunk_id(s) not present in evidence_chunk_ids "
                f"(a generator cannot cite evidence it wasn't given): {unknown}"
            )
        return self

    @model_validator(mode="after")
    def _should_answer_implies_content(self) -> "GeneratedAnswer":
        if self.should_answer and not self.answer.strip():
            raise ValueError("should_answer=True but answer is empty.")
        if self.should_answer and not self.sources:
            raise ValueError("should_answer=True but sources is empty — an answer must cite evidence.")
        return self
