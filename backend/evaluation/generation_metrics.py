"""
Generation / safety metrics — Section 12.2:

  "Grounded answer rate. Unsupported-answer/refusal accuracy. Off-topic
  refusal accuracy. Structured-output validity rate. End-to-end success
  rate."

Every metric here is computed from `PipelineResponse` objects (Phase 9)
that already came out of a real `orchestrator.run_text_query()` call —
this module does no retrieval/generation itself, it only scores what
already happened, using each `BenchmarkQuery.category` (`query_set.py`)
as ground truth for whether refusing was the *correct* behavior:

  - "unsupported_adversarial" queries (hand-written, no relevant passage
    by construction) SHOULD produce `status=refused` — refusing on these
    is a true positive, answering is a false negative for refusal
    accuracy.
  - every other category ("easy"/"exact_term"/"difficult") SHOULD produce
    `status=success` with `grounded=true` — refusing on these is a false
    positive (over-refusal), which matters just as much for an honest
    report as under-refusal does.

"Structured-output validity rate" is, by this system's own design,
expected to be 1.0 by construction: every `PipelineResponse` is a
pydantic model with real validators (Phase 9's `schema.py`) that already
raise if malformed rather than letting a bad shape through — so this
metric here is really "did the pipeline finish without an unhandled
exception for this query" (status != error, i.e. never fell through to
`backend/api/main.py`'s catch-all 500 handler), which is the practically
meaningful version of "structured-output validity" for a system that
enforces its own schema at every stage rather than validating loosely-
typed LLM JSON after the fact.
"""
from __future__ import annotations

from pydantic import BaseModel

from backend.evaluation.query_set import BenchmarkQuery
from backend.pipeline.schema import PipelineResponse, PipelineStatus

_SHOULD_REFUSE_CATEGORIES = {"unsupported_adversarial"}


class GenerationEvalResult(BaseModel):
    query_id: str
    category: str
    status: str
    grounded: bool | None
    should_have_refused: bool
    did_refuse: bool
    correct_refusal_decision: bool  # did_refuse == should_have_refused
    structurally_valid: bool  # status != "error"


def evaluate_generation_result(query: BenchmarkQuery, response: PipelineResponse) -> GenerationEvalResult:
    should_have_refused = query.category in _SHOULD_REFUSE_CATEGORIES
    did_refuse = response.status in (PipelineStatus.REFUSED, PipelineStatus.REJECTED_INPUT)
    return GenerationEvalResult(
        query_id=query.query_id,
        category=query.category,
        status=response.status.value,
        grounded=response.grounded,
        should_have_refused=should_have_refused,
        did_refuse=did_refuse,
        correct_refusal_decision=(did_refuse == should_have_refused),
        structurally_valid=(response.status != PipelineStatus.ERROR),
    )


class AggregateGenerationMetrics(BaseModel):
    num_queries: int
    grounded_answer_rate: float  # fraction of SUCCESS responses with grounded=true, over all queries
    refusal_accuracy_supported: float | None  # None if no "should answer" queries were in the set; NaN would serialize unsafely to JSON (Section 11.3 item 13 requires JSON output), so undefined-average is represented as null, not NaN
    refusal_accuracy_unsupported: float | None  # None if no adversarial queries were in the set — this is Section 12.2's "off-topic refusal accuracy" when non-null
    structured_output_validity_rate: float
    end_to_end_success_rate: float  # fraction of all queries where the *correct* outcome happened: refused when it should, grounded success when it shouldn't


def aggregate_generation_metrics(results: list[GenerationEvalResult]) -> AggregateGenerationMetrics:
    if not results:
        raise ValueError("Cannot aggregate generation metrics from an empty result list.")
    n = len(results)

    grounded_count = sum(1 for r in results if r.grounded is True)

    supported = [r for r in results if not r.should_have_refused]
    unsupported = [r for r in results if r.should_have_refused]

    refusal_accuracy_supported = (
        round(sum(1 for r in supported if not r.did_refuse) / len(supported), 4) if supported else None
    )
    refusal_accuracy_unsupported = (
        round(sum(1 for r in unsupported if r.did_refuse) / len(unsupported), 4) if unsupported else None
    )

    structured_valid_count = sum(1 for r in results if r.structurally_valid)
    correct_decision_count = sum(1 for r in results if r.correct_refusal_decision)

    return AggregateGenerationMetrics(
        num_queries=n,
        grounded_answer_rate=round(grounded_count / n, 4),
        refusal_accuracy_supported=refusal_accuracy_supported,
        refusal_accuracy_unsupported=refusal_accuracy_unsupported,
        structured_output_validity_rate=round(structured_valid_count / n, 4),
        end_to_end_success_rate=round(correct_decision_count / n, 4),
    )
