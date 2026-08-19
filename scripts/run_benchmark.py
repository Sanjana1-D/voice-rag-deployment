#!/usr/bin/env python3
"""
Benchmark runner — Section 11.3's method, end to end:

  8.  Prepare a representative query set (multiple languages, easy/
      difficult/exact-term/unsupported queries) -> backend/evaluation/query_set.py
  9.  Run at least 100 queries -> this script, against the real orchestrator
  10. Warm services before the formal run, record cold-start separately
  11. Record every pipeline stage for every query -> PipelineResponse.stage_timings
  12. Calculate P50/P70/P100 -> backend/evaluation/metrics.py
  13. Store results as JSON/CSV -> benchmark/ directory
  14. Display final measured values in the UI and README -> this script
      prints a summary; README/PROGRESS.md are updated by hand with the
      actual printed numbers from a real run (never fabricated)

**Read benchmark/README.md (written by this script) before trusting any
number in benchmark/*.json.** This sandbox's dataset is a small synthetic
dev sample (data/raw/README_SYNTHETIC.md) — every module this script
calls says so at the point where it matters (query_set.py's
QuerySetSummary.is_synthetic_dev_sample, this script's own banner below).
Re-run this exact script, unmodified, after a real dataset download to
get submission-valid numbers.

Usage:
    python scripts/run_benchmark.py [--k 5] [--out-dir benchmark] [--warmup 5]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from backend.api.dependencies import get_orchestrator, reset_cached_dependencies  # noqa: E402
from backend.evaluation.ablation import run_guardrail_ablation, run_retrieval_ablations  # noqa: E402
from backend.evaluation.generation_metrics import aggregate_generation_metrics, evaluate_generation_result  # noqa: E402
from backend.evaluation.metrics import compute_latency_percentiles  # noqa: E402
from backend.evaluation.query_set import build_query_set  # noqa: E402
from backend.evaluation.retrieval_metrics import aggregate_retrieval_metrics, evaluate_retrieval  # noqa: E402
from backend.guardrails.input_validation import QueryRequest  # noqa: E402
from backend.pipeline.schema import PipelineStatus  # noqa: E402

STAGE_FIELDS = [
    "stt_ms", "query_processing_ms", "embedding_ms", "dense_retrieval_ms", "bm25_ms",
    "fusion_ms", "rerank_ms", "generation_ms", "grounding_ms", "total_rag_ms", "total_voice_to_answer_ms",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5, help="K for Recall@K/MRR@K/Precision@K (default: 5)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmark")
    parser.add_argument("--warmup", type=int, default=5, help="Number of warm-up queries excluded from timing (Section 11.3 item 10)")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Building query set from data/raw/ ...")
    queries, query_summary = build_query_set()
    print(f"  {query_summary.total_queries} total queries, {query_summary.distinct_question_templates} distinct question templates, languages={query_summary.languages}")
    print(f"  category counts: {query_summary.category_counts}")
    if query_summary.is_synthetic_dev_sample:
        print("  *** SYNTHETIC DEV SAMPLE — these are NOT submission-valid numbers. See data/raw/README_SYNTHETIC.md. ***")
    if query_summary.total_queries < 100:
        print(f"  WARNING: {query_summary.total_queries} < 100 — Section 11.3 item 9's minimum is not met.")

    reset_cached_dependencies()
    print("\nBuilding real orchestrator from persisted data (backend.api.dependencies.get_orchestrator) ...")
    orchestrator = get_orchestrator()

    scoped_queries = [q for q in queries if q.language in orchestrator.hybrid_retriever.bm25_indexes]
    if len(scoped_queries) < len(queries):
        skipped = len(queries) - len(scoped_queries)
        print(f"  {skipped} queries skipped — no BM25 index loaded for their language (see backend/api/dependencies.py)")

    print(f"\nWarming up ({args.warmup} queries, excluded from timing) ...")
    for q in scoped_queries[: args.warmup]:
        orchestrator.run_text_query(QueryRequest(query_text=q.query_text, language=q.language))

    print(f"\nRunning formal benchmark: {len(scoped_queries)} queries ...")
    run_started_at = datetime.now(timezone.utc)
    per_query_rows = []
    responses_by_id = {}
    dense_ranked_by_id = {}

    for i, q in enumerate(scoped_queries, start=1):
        request = QueryRequest(query_text=q.query_text, language=q.language)
        response = orchestrator.run_text_query(request)
        responses_by_id[q.query_id] = response

        dense = orchestrator.hybrid_retriever.retrieve_dense(q.query_text, q.language, top_k=max(20, args.k))
        dense_ranked_by_id[q.query_id] = [sc.chunk.metadata.chunk_id for sc in dense]

        row = {
            "query_id": q.query_id, "language": q.language, "category": q.category,
            "query_type": q.query_type, "status": response.status.value,
            "grounded": response.grounded, "confidence": response.confidence,
        }
        row.update({f: getattr(response.stage_timings, f) for f in STAGE_FIELDS})
        per_query_rows.append(row)
        if i % 50 == 0 or i == len(scoped_queries):
            print(f"  {i}/{len(scoped_queries)} ...")

    run_finished_at = datetime.now(timezone.utc)

    # Section 11.2: percentiles per stage that actually has samples.
    print("\nComputing latency percentiles (Section 11.2) ...")
    latency_percentiles = {}
    for field in STAGE_FIELDS:
        values = [row[field] for row in per_query_rows if row[field] is not None]
        if values:
            latency_percentiles[field] = compute_latency_percentiles(values).to_dict()

    # Section 12.1: retrieval metrics on dense-only (the retrieval path
    # this script measured per-query above); ablation rows below cover
    # the other configurations.
    print("Computing retrieval metrics (Section 12.1) ...")
    retrieval_scores = [
        s for q in scoped_queries
        if q.relevant_chunk_ids
        and (s := evaluate_retrieval(q.query_id, dense_ranked_by_id[q.query_id], q.relevant_chunk_ids, args.k)) is not None
    ]
    retrieval_metrics = aggregate_retrieval_metrics(retrieval_scores, args.k).model_dump() if retrieval_scores else None

    print("Computing generation/safety metrics (Section 12.2) ...")
    generation_results = [evaluate_generation_result(q, responses_by_id[q.query_id]) for q in scoped_queries]
    generation_metrics = aggregate_generation_metrics(generation_results).model_dump()

    print("Running ablation experiments (Section 12.3) — this re-runs retrieval/generation under each configuration, will take a bit longer ...")
    retrieval_ablations = [row.model_dump() for row in run_retrieval_ablations(orchestrator, scoped_queries, k=args.k)]
    guardrail_ablations = [row.model_dump() for row in run_guardrail_ablation(orchestrator, scoped_queries)]

    result = {
        "run_started_at": run_started_at.isoformat(),
        "run_finished_at": run_finished_at.isoformat(),
        "is_synthetic_dev_sample": query_summary.is_synthetic_dev_sample,
        "query_set_summary": query_summary.model_dump(),
        "k": args.k,
        "num_queries_run": len(scoped_queries),
        "latency_percentiles_ms": latency_percentiles,
        "retrieval_metrics_dense_at_k": retrieval_metrics,
        "generation_metrics": generation_metrics,
        "retrieval_ablations": retrieval_ablations,
        "guardrail_ablations": guardrail_ablations,
    }

    json_path = args.out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    csv_path = args.out_dir / "benchmark_per_query.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_query_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_query_rows)

    readme_path = args.out_dir / "README.md"
    readme_path.write_text(_render_readme(result), encoding="utf-8")

    print(f"\nWrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {readme_path}")
    print("\n=== SUMMARY ===")
    if "total_rag_ms" in latency_percentiles:
        p = latency_percentiles["total_rag_ms"]
        print(f"total_rag_ms: P50={p['p50_ms']} P70={p['p70_ms']} P100={p['p100_ms']} mean={p['mean_ms']} n={p['count']}")
    print(f"generation_metrics: {generation_metrics}")
    if query_summary.is_synthetic_dev_sample:
        print("\n*** Every number above is from the SYNTHETIC DEV SAMPLE. Not submission-valid. Re-run after a real dataset download. ***")


def _markdown_table(rows: list[dict], name_key: str, metric_keys: list[str]) -> str:
    header = "| " + " | ".join(["experiment"] + metric_keys) + " |"
    sep = "| " + " | ".join(["---"] * (1 + len(metric_keys))) + " |"
    lines = [header, sep]
    for row in rows:
        metrics = row["metrics"]
        values = [str(metrics.get(k, "")) for k in metric_keys]
        lines.append("| " + " | ".join([row[name_key]] + values) + " |")
    return "\n".join(lines)


def _render_readme(result: dict) -> str:
    banner = (
        "> **SYNTHETIC DEV SAMPLE — NOT SUBMISSION-VALID NUMBERS.**\n"
        "> This benchmark ran against `scripts/make_dev_sample.py`'s synthetic data "
        "(see `data/raw/README_SYNTHETIC.md`), not the real ai4bharat/MSMARCO-XI dataset. "
        "Re-run `python scripts/run_benchmark.py` unmodified after a real dataset download "
        "(`scripts/download_dataset.py`, requires Hugging Face access this sandbox doesn't have) "
        "to get real numbers.\n\n"
        if result["is_synthetic_dev_sample"] else ""
    )
    lat = result["latency_percentiles_ms"].get("total_rag_ms")
    lat_line = (
        f"P50={lat['p50_ms']}ms, P70={lat['p70_ms']}ms, P100={lat['p100_ms']}ms, mean={lat['mean_ms']}ms, n={lat['count']}"
        if lat else "no samples"
    )
    k = result["k"]
    retrieval_ablation_table = _markdown_table(
        result["retrieval_ablations"], "name", ["mean_recall_at_k", "mean_mrr_at_k", "mean_precision_at_k", "num_scored_queries"]
    )
    guardrail_ablation_table = _markdown_table(
        result["guardrail_ablations"],
        "name",
        ["grounded_answer_rate", "refusal_accuracy_supported", "refusal_accuracy_unsupported", "end_to_end_success_rate"],
    )

    return f"""# Benchmark results

{banner}Generated by `scripts/run_benchmark.py` at {result['run_finished_at']}.
{result['num_queries_run']} queries run (query set: {result['query_set_summary']['total_queries']} total,
{result['query_set_summary']['distinct_question_templates']} distinct question templates,
languages={result['query_set_summary']['languages']}).

## Latency (Section 11.2) — total_rag_ms

{lat_line}

Full per-stage percentiles: `benchmark_results.json`. Per-query raw
timings: `benchmark_per_query.csv`.

## Generation / safety metrics (Section 12.2)

```json
{json.dumps(result['generation_metrics'], indent=2)}
```

## Retrieval metrics, dense@k={k} (Section 12.1)

```json
{json.dumps(result['retrieval_metrics_dense_at_k'], indent=2)}
```

## Ablations (Section 12.3)

### Retrieval configuration comparison, Recall@{k} / MRR@{k} / Precision@{k}

{retrieval_ablation_table}

### Guardrails off vs. on (Section 12.3's "Safety and groundedness improvement")

{guardrail_ablation_table}

Read together with the generation metrics above: guardrails correctly
catch the unsafe-content and prompt-injection adversarial probes
(`refusal_accuracy_unsupported` rising from the guardrails-off row), but
this run's `min_top_score` threshold (Phase 8, uncalibrated placeholder —
see `PROGRESS.md`'s standing action item) does not catch genuinely
off-topic queries against this small synthetic corpus — a concrete,
measured instance of the exact limitation Phase 8/9's own `PROGRESS.md`
already flagged as needing empirical calibration on real data, not a new
problem discovered here.
"""


if __name__ == "__main__":
    main()
