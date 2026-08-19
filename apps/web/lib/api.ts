import type { HealthResponse, MetricsResponse, QueryHTTPResponse } from "./types";

// Reads NEXT_PUBLIC_API_BASE_URL, already declared in .env.example (Phase
// 0) and wired into docker-compose.yml's `web` service — reused here, not
// a new env var. Falls back to localhost:8000 for `next dev` without a
// .env.local present.
const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
    this.name = "ApiError";
  }
}

async function parseOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail ?? JSON.stringify(body);
    } catch {
      // response body wasn't JSON — fall back to statusText, already set above
    }
    throw new ApiError(detail, response.status);
  }
  return response.json() as Promise<T>;
}

export async function textQuery(queryText: string, language: string): Promise<QueryHTTPResponse> {
  const response = await fetch(`${API_BASE_URL}/api/text/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query_text: queryText, language }),
  });
  return parseOrThrow<QueryHTTPResponse>(response);
}

export async function voiceQuery(audioBlob: Blob, language: string): Promise<QueryHTTPResponse> {
  // backend/api/main.py's POST /api/voice/query only requires `file` +
  // `language` — server-side duration extraction (backend/api/main.py's
  // _wav_duration_seconds()) is WAV-only and best-effort, so no
  // duration_seconds field is sent from here; a webm/opus recording
  // (what MediaRecorder actually produces cross-browser) simply won't
  // trigger the audio-duration guardrail check server-side, only the
  // size-based one — the same honestly-scoped gap main.py's own
  // docstring documents, not papered over here either.
  const formData = new FormData();
  formData.append("file", audioBlob, "recording.webm");
  formData.append("language", language);

  const response = await fetch(`${API_BASE_URL}/api/voice/query`, {
    method: "POST",
    body: formData,
  });
  return parseOrThrow<QueryHTTPResponse>(response);
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/api/health`);
  return parseOrThrow<HealthResponse>(response);
}

// Section 15.4: "P50/P70/P100 benchmark summary" in the expandable
// technical panel. Deliberately this process's own live aggregate
// (GET /api/metrics, backend/api/metrics_store.py) rather than a
// hardcoded number — reflects real traffic this server has actually
// handled, honestly empty (null percentiles) until at least one request
// has gone through, same "never invent latency numbers" discipline
// Section 11 states for the backend, carried through to what's displayed.
export async function fetchMetrics(): Promise<MetricsResponse> {
  const response = await fetch(`${API_BASE_URL}/api/metrics`);
  return parseOrThrow<MetricsResponse>(response);
}
