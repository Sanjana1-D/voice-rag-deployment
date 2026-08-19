import type { QueryHTTPResponse } from "@/lib/types";

interface AnswerPanelProps {
  response: QueryHTTPResponse;
}

// Section 15.1's mockup: "ANSWER / ... / Sources 3  Confidence 94%" for a
// success, and Section 15.2's "Refused — clear explanation that evidence
// is insufficient" for a refusal. Both states render here, distinctly —
// a refusal is not styled as a degraded/error answer, it's a legitimate,
// clearly-labeled outcome (the whole point of Section 10's guardrails is
// that a refusal is the *correct* behavior sometimes, not a failure to
// hide).
export default function AnswerPanel({ response }: AnswerPanelProps) {
  if (response.status === "success") {
    return (
      <div className="rounded-xl border border-panelBorder bg-panel p-5">
        <div className="mb-2 text-xs font-semibold uppercase tracking-widest text-accent">Answer</div>
        <p className="text-lg leading-relaxed text-white">{response.answer}</p>
        <div className="mt-4 flex items-center gap-4 text-xs text-muted">
          <span>Sources {response.sources.length}</span>
          {response.confidence !== null && <span>Confidence {Math.round(response.confidence * 100)}%</span>}
          {response.query_type && <span>Type {response.query_type}</span>}
        </div>
      </div>
    );
  }

  if (response.status === "refused") {
    return (
      <div className="rounded-xl border border-warn/30 bg-warn/5 p-5">
        <div className="mb-2 text-xs font-semibold uppercase tracking-widest text-warn">Refused</div>
        <p className="text-sm leading-relaxed text-white/90">{response.error_message}</p>
        <p className="mt-2 text-xs text-muted">
          The system found this outside what it can confidently answer from the indexed corpus, rather than
          guessing.
        </p>
      </div>
    );
  }

  // rejected_input / error
  return (
    <div className="rounded-xl border border-danger/30 bg-danger/5 p-5">
      <div className="mb-2 text-xs font-semibold uppercase tracking-widest text-danger">
        {response.status === "rejected_input" ? "Invalid request" : "Error"}
      </div>
      <p className="text-sm leading-relaxed text-white/90">{response.error_message}</p>
    </div>
  );
}
