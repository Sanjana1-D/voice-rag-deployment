"use client";

import { useCallback, useState } from "react";
import AnswerPanel from "@/components/AnswerPanel";
import HealthIndicator from "@/components/HealthIndicator";
import LatencyPanel from "@/components/LatencyPanel";
import MicButton from "@/components/MicButton";
import SourcePanel from "@/components/SourcePanel";
import StatusBadges from "@/components/StatusBadges";
import TranscriptPanel from "@/components/TranscriptPanel";
import { ApiError, textQuery, voiceQuery } from "@/lib/api";
import { SUPPORTED_LANGUAGES, type QueryHTTPResponse } from "@/lib/types";

// Section 15.2 lists 8 UI states: Idle, Listening, Transcribing,
// Searching, Generating, Verified, Refused, Error. This app's backend
// (Section 14) is a single synchronous POST per query — there is no
// server-sent-events/streaming channel reporting "now transcribing / now
// searching / now generating" as separate observable moments (Phase 9's
// orchestrator runs all of that inside one request-response cycle, and
// Section 14's endpoint table doesn't specify streaming). Collapsing
// Transcribing/Searching/Generating into one honest "Processing" state
// here — rather than fabricating fake intermediate progress the frontend
// has no real signal for — is a deliberate, documented scoping decision,
// not a silent shortcut. Splitting these into real, separately-observable
// states would need a streaming upgrade to POST /api/voice/query and
// /api/text/query (e.g. Server-Sent Events emitting a stage-name event
// per orchestrator stage) — noted as a genuine Phase 13 (Optimization)
// candidate, not built here.
type UiState = "idle" | "listening" | "processing" | "verified" | "refused" | "error";

export default function HomePage() {
  const [uiState, setUiState] = useState<UiState>("idle");
  const [language, setLanguage] = useState("hi");
  const [textInput, setTextInput] = useState("");
  const [response, setResponse] = useState<QueryHTTPResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const runQuery = useCallback(async (fn: () => Promise<QueryHTTPResponse>) => {
    setUiState("processing");
    setErrorMessage(null);
    setResponse(null);
    try {
      const result = await fn();
      setResponse(result);
      setUiState(result.status === "success" ? "verified" : result.status === "refused" ? "refused" : "error");
    } catch (err) {
      setUiState("error");
      setErrorMessage(err instanceof ApiError ? err.message : "Could not reach the backend. Is it running?");
    }
  }, []);

  const handleRecordingComplete = useCallback(
    (blob: Blob) => {
      runQuery(() => voiceQuery(blob, language));
    },
    [language, runQuery]
  );

  const handleTextSubmit = useCallback(
    (e: React.FormEvent) => {
      e.preventDefault();
      if (!textInput.trim()) return;
      runQuery(() => textQuery(textInput, language));
    },
    [textInput, language, runQuery]
  );

  const handleMicError = useCallback((message: string) => {
    setUiState("error");
    setErrorMessage(message);
  }, []);

  const headerLatency = response?.stage_timings.total_voice_to_answer_ms ?? response?.stage_timings.total_rag_ms;

  return (
    <main className="mx-auto flex min-h-screen max-w-2xl flex-col gap-6 px-6 py-10">
      <header className="flex items-center justify-between">
        <div>
          <h1 className="text-sm font-bold tracking-[0.2em] text-accent">VOICE RAG</h1>
          <p className="mt-1 text-xs text-muted">Ask the knowledge base</p>
        </div>
        <div className="flex flex-col items-end gap-1.5">
          <HealthIndicator />
          {headerLatency !== undefined && headerLatency !== null && (
            <span className="rounded-full border border-panelBorder px-3 py-1 font-mono text-xs text-muted">
              {headerLatency.toFixed(0)} ms
            </span>
          )}
        </div>
      </header>

      <section className="flex flex-col items-center gap-4 rounded-2xl border border-panelBorder bg-panel/40 py-8">
        <MicButton
          disabled={uiState === "processing"}
          isListening={uiState === "listening"}
          onRecordingComplete={handleRecordingComplete}
          onListeningChange={(listening) => setUiState(listening ? "listening" : "idle")}
          onError={handleMicError}
        />
        <div className="w-full max-w-xs px-6">
          <label htmlFor="language-select" className="mb-1 block text-xs text-muted">
            Language
          </label>
          <select
            id="language-select"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            className="w-full rounded-lg border border-panelBorder bg-ink px-3 py-2 text-sm text-white focus:border-accent focus:outline-none"
          >
            {SUPPORTED_LANGUAGES.map(({ code, label }) => (
              <option key={code} value={code}>
                {label}
              </option>
            ))}
          </select>
        </div>
      </section>

      {/* Section 8.2: "Optional text input fallback for testing and accessibility." */}
      <form onSubmit={handleTextSubmit} className="flex gap-2">
        <input
          type="text"
          value={textInput}
          onChange={(e) => setTextInput(e.target.value)}
          placeholder="Or type your question…"
          disabled={uiState === "processing"}
          className="flex-1 rounded-lg border border-panelBorder bg-panel px-4 py-2.5 text-sm text-white placeholder:text-muted focus:border-accent focus:outline-none disabled:opacity-50"
        />
        <button
          type="submit"
          disabled={uiState === "processing" || !textInput.trim()}
          className="rounded-lg border border-accent/40 bg-accentSoft px-4 py-2.5 text-sm font-medium text-accent transition hover:bg-accentSoft/70 disabled:cursor-not-allowed disabled:opacity-40"
        >
          Ask
        </button>
      </form>

      {uiState === "processing" && (
        <div className="flex items-center gap-3 rounded-xl border border-panelBorder bg-panel px-5 py-4 text-sm text-muted">
          <span className="h-2 w-2 animate-pulse rounded-full bg-accent" />
          Transcribing, searching, and generating…
        </div>
      )}

      {uiState === "error" && !response && errorMessage && (
        <div className="rounded-xl border border-danger/30 bg-danger/5 px-5 py-4 text-sm text-danger">
          {errorMessage}
        </div>
      )}

      {response && (uiState === "verified" || uiState === "refused" || uiState === "error") && (
        <div className="flex flex-col gap-4">
          {response.transcript && <TranscriptPanel transcript={response.transcript} />}
          <StatusBadges response={response} />
          <AnswerPanel response={response} />
          <SourcePanel response={response} />
          <LatencyPanel response={response} />
        </div>
      )}
    </main>
  );
}
