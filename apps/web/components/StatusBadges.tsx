import type { QueryHTTPResponse } from "@/lib/types";

interface StatusBadgesProps {
  response: QueryHTTPResponse;
}

// Section 15.1's mockup: "✓ Kannada ✓ Retrieved ✓ Grounded" — three
// badges reflecting what actually happened for this response, not a
// static decoration. "Retrieved" reflects whether retrieval ran at all
// (dense_retrieval_ms populated — it's null when a query was refused
// before retrieval, e.g. an unsafe/injected query, per Phase 9's early
// short-circuit); "Grounded" reflects the response's own `grounded` flag
// from Phase 7's GeneratedAnswer, not merely "an answer was returned."
export default function StatusBadges({ response }: StatusBadgesProps) {
  const retrieved = response.stage_timings.dense_retrieval_ms !== null;
  const grounded = response.grounded === true;

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <Badge label={response.language.toUpperCase()} ok={true} />
      <Badge label="Retrieved" ok={retrieved} />
      <Badge label="Grounded" ok={grounded} />
    </div>
  );
}

function Badge({ label, ok }: { label: string; ok: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 font-medium ${
        ok ? "border-accent/40 bg-accentSoft/60 text-accent" : "border-panelBorder bg-panel text-muted"
      }`}
    >
      {ok ? "✓" : "·"} {label}
    </span>
  );
}
