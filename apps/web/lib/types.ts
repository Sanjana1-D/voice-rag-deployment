// Hand-mirrors backend/api/schemas.py field-for-field. Kept manual rather
// than codegen'd from FastAPI's /openapi.json for the same reason
// backend/api/schemas.py itself gives for keeping HTTP schemas separate
// from internal ones: small, stable surface, worth the one-file
// maintenance cost. If these drift, /openapi.json (FastAPI ships it for
// free) is the source of truth to re-check against — a reasonable Phase
// 13 (Optimization) candidate to actually generate this file, not done
// here to avoid adding a codegen step for four small interfaces.

export type PipelineStatus = "success" | "refused" | "rejected_input" | "error";

export interface GuardrailVerdict {
  stage: string;
  check_name: string;
  passed: boolean;
  action: string;
  reason: string;
  details: Record<string, unknown>;
}

export interface StageTimings {
  stt_ms: number | null;
  query_processing_ms: number | null;
  embedding_ms: number | null;
  dense_retrieval_ms: number | null;
  bm25_ms: number | null;
  fusion_ms: number | null;
  rerank_ms: number | null;
  generation_ms: number | null;
  grounding_ms: number | null;
  total_rag_ms: number | null;
  total_voice_to_answer_ms: number | null;
  // Section 15.4: "Retrieval count and reranking count." Kept as its own
  // typed pair (not folded into the generic ms-keyed timings map) so
  // components render them distinctly from millisecond values — see
  // LatencyPanel.tsx.
  retrieved_candidate_count: number | null;
  reranked_candidate_count: number | null;
}

// backend/pipeline/schema.py: SourceCitation — the fuller Section 15.3
// detail (real passage text/metadata), additive alongside `sources`
// (which stays the bare chunk_id list, Phase 7's original contract).
export interface SourceCitation {
  chunk_id: string;
  text: string;
  language: string;
  chunk_strategy: string;
  title: string | null;
  url: string | null;
}

// backend/api/schemas.py: QueryHTTPResponse — the shared response shape
// for both POST /api/text/query and POST /api/voice/query.
export interface QueryHTTPResponse {
  request_id: string;
  status: PipelineStatus;
  language: string;
  answer: string | null;
  confidence: number | null;
  grounded: boolean | null;
  sources: string[];
  source_citations: SourceCitation[];
  transcript: string | null;
  query_type: string | null;
  stage_timings: StageTimings;
  guardrail_verdicts: GuardrailVerdict[];
  error_message: string | null;
}

// backend/api/schemas.py: ComponentStatus / HealthResponse
export interface ComponentStatus {
  name: string;
  healthy: boolean;
  detail: string | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  components: ComponentStatus[];
}

// backend/api/schemas.py: MetricsResponse — total_rag_latency_ms /
// total_voice_to_answer_latency_ms are LatencyPercentiles.to_dict()
// shapes (backend/evaluation/metrics.py) or null when no samples exist
// yet for that measurement.
export interface LatencyPercentiles {
  p50_ms: number;
  p70_ms: number;
  p100_ms: number;
  min_ms: number;
  mean_ms: number;
  count: number;
}

export interface MetricsResponse {
  total_requests: number;
  status_counts: Record<string, number>;
  language_counts: Record<string, number>;
  total_rag_latency_ms: LatencyPercentiles | null;
  total_voice_to_answer_latency_ms: LatencyPercentiles | null;
}

// The 14 MSMARCO-XI language codes (backend.guardrails.input_validation.
// SUPPORTED_LANGUAGES, Phase 8) — kept in sync manually for the same
// "small, stable schema" reason noted above.
export const SUPPORTED_LANGUAGES: { code: string; label: string }[] = [
  { code: "as", label: "Assamese" },
  { code: "bn", label: "Bengali" },
  { code: "gu", label: "Gujarati" },
  { code: "hi", label: "Hindi" },
  { code: "kn", label: "Kannada" },
  { code: "ml", label: "Malayalam" },
  { code: "mr", label: "Marathi" },
  { code: "ne", label: "Nepali" },
  { code: "or", label: "Odia" },
  { code: "pa", label: "Punjabi" },
  { code: "sa", label: "Sanskrit" },
  { code: "ta", label: "Tamil" },
  { code: "te", label: "Telugu" },
  { code: "ur", label: "Urdu" },
];
