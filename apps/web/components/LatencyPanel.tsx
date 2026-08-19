"use client";

import { useState } from "react";
import { fetchMetrics } from "@/lib/api";
import type { LatencyPercentiles, MetricsResponse, QueryHTTPResponse } from "@/lib/types";

interface LatencyPanelProps {
  response: QueryHTTPResponse;
}

const STAGE_LABELS: Record<string, string> = {
  stt_ms: "Speech-to-text",
  query_processing_ms: "Query processing",
  embedding_ms: "Embedding",
  dense_retrieval_ms: "Dense retrieval",
  bm25_ms: "BM25 (sparse)",
  fusion_ms: "RRF fusion",
  rerank_ms: "Reranking",
  generation_ms: "Generation",
  grounding_ms: "Grounding verification",
  total_rag_ms: "Total (retrieval → answer)",
  total_voice_to_answer_ms: "Total (voice → answer)",
};

// These two live on the same StageTimings object as the ms fields above
// but are counts, not durations -- rendered in their own section below,
// deliberately excluded from the generic ms-keyed loop (which appends
// " ms" to every value) so a candidate count never gets mislabeled as a
// duration.
const COUNT_KEYS = new Set(["retrieved_candidate_count", "reranked_candidate_count"]);

function PercentileRow({ label, data }: { label: string; data: LatencyPercentiles | null }) {
  if (!data) {
    return (
      <div className="flex items-center justify-between text-xs">
        <span className="text-muted">{label}</span>
        <span className="text-white/40">no samples yet</span>
      </div>
    );
  }
  return (
    <div className="text-xs">
      <div className="mb-1 text-muted">
        {label} <span className="text-white/40">({data.count} sample{data.count === 1 ? "" : "s"})</span>
      </div>
      <div className="flex gap-4 font-mono text-white/80">
        <span>P50 {data.p50_ms.toFixed(0)}ms</span>
        <span>P70 {data.p70_ms.toFixed(0)}ms</span>
        <span>P100 {data.p100_ms.toFixed(0)}ms</span>
      </div>
    </div>
  );
}

// Section 15.4: "Expandable developer view ... Stage timings ... P50/P70/
// P100 benchmark summary ... Retrieval count and reranking count ...
// Grounding status ... This helps judges see the engineering depth."
// Collapsed by default (Section 15's "visually polished but not
// over-animated" -- a wall of numbers isn't the first thing a user should
// see). Benchmark percentiles are fetched lazily on first expand, not on
// every page load, and reflect this running server's own live traffic
// (GET /api/metrics) -- honestly empty until at least one request has
// gone through, never a fabricated number. Grounding status is also shown
// via StatusBadges at the top level (Section 15.1's mockup); repeated
// here too so the technical panel is self-contained for a judge who only
// reads this panel's itemized list.
export default function LatencyPanel({ response }: LatencyPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(false);

  const timings = Object.entries(response.stage_timings).filter(
    ([k, v]) => v !== null && !COUNT_KEYS.has(k)
  ) as [string, number][];

  const handleToggle = () => {
    const next = !expanded;
    setExpanded(next);
    if (next && !metrics && !metricsLoading) {
      setMetricsLoading(true);
      setMetricsError(null);
      fetchMetrics()
        .then(setMetrics)
        .catch(() => setMetricsError("Could not load benchmark summary."))
        .finally(() => setMetricsLoading(false));
    }
  };

  const groundingLabel =
    response.grounded === null ? "n/a (no answer generated)" : response.grounded ? "Grounded ✓" : "Not grounded ✗";

  return (
    <div className="rounded-xl border border-panelBorder bg-panel">
      <button
        type="button"
        onClick={handleToggle}
        className="flex w-full items-center justify-between px-5 py-3 text-left text-xs font-semibold uppercase tracking-widest text-muted hover:text-accent"
      >
        <span>Technical detail</span>
        <span>{expanded ? "−" : "+"}</span>
      </button>
      {expanded && (
        <div className="space-y-4 border-t border-panelBorder px-5 py-4">
          <div>
            <div className="mb-2 text-xs font-semibold text-muted">Stage timings</div>
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
              {timings.map(([key, value]) => (
                <div key={key} className="contents">
                  <dt className="text-muted">{STAGE_LABELS[key] ?? key}</dt>
                  <dd className="text-right font-mono text-white/80">{value.toFixed(1)} ms</dd>
                </div>
              ))}
            </dl>
          </div>

          <div>
            <div className="mb-2 text-xs font-semibold text-muted">Retrieval / reranking</div>
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
              <dt className="text-muted">Candidates retrieved</dt>
              <dd className="text-right font-mono text-white/80">
                {response.stage_timings.retrieved_candidate_count ?? "—"}
              </dd>
              <dt className="text-muted">Candidates after rerank</dt>
              <dd className="text-right font-mono text-white/80">
                {response.stage_timings.reranked_candidate_count ?? "—"}
              </dd>
              <dt className="text-muted">Grounding status</dt>
              <dd className="text-right font-mono text-white/80">{groundingLabel}</dd>
            </dl>
          </div>

          <div>
            <div className="mb-2 text-xs font-semibold text-muted">Benchmark summary (this server, live)</div>
            {metricsLoading && <div className="text-xs text-white/40">Loading…</div>}
            {metricsError && <div className="text-xs text-danger">{metricsError}</div>}
            {metrics && (
              <div className="space-y-2">
                <PercentileRow label="Text/voice → answer (RAG)" data={metrics.total_rag_latency_ms} />
                <PercentileRow label="Voice → answer (incl. STT)" data={metrics.total_voice_to_answer_latency_ms} />
              </div>
            )}
          </div>

          {response.guardrail_verdicts.length > 0 && (
            <div>
              <div className="mb-2 text-xs font-semibold text-muted">Guardrail checks</div>
              <ul className="space-y-1.5">
                {response.guardrail_verdicts.map((v, i) => (
                  <li key={`${v.check_name}-${i}`} className="flex items-start gap-2 text-xs">
                    <span className={v.passed ? "text-accent" : "text-warn"}>{v.passed ? "✓" : "✗"}</span>
                    <span className="text-white/70">
                      <span className="font-mono text-muted">{v.stage}</span> — {v.reason}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
