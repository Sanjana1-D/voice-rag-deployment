import type { QueryHTTPResponse } from "@/lib/types";

interface SourcePanelProps {
  response: QueryHTTPResponse;
}

// Section 15.3: "Show top supporting passages. Show title/source metadata
// when available. Show a chunk identifier for traceability. Optionally
// highlight the relevant evidence span. Do not overwhelm the user with
// all retrieved candidates."
//
// `source_citations` (backend/pipeline/schema.py's SourceCitation, joined
// against the actual evidence the generator was shown -- see
// orchestrator.py's build_source_citations()) carries real passage text,
// not just the bare chunk_id `sources` provides -- this is what actually
// satisfies "show top supporting passages," the primary bullet here.
// Already the *cited* subset (Phase 7's GeneratedAnswer.sources), not the
// full reranked evidence list, so "do not overwhelm" is satisfied by
// construction, no extra truncation logic needed.
//
// title/url stay unshown because MSMARCO-XI has neither at the passage
// level (docs/DATASET_SCHEMA.md, Phase 1's real finding) -- "when
// available" for this corpus means "not available," so nothing is
// fabricated here; language and chunk strategy (real, always-available
// metadata) are shown instead, in that spirit.
//
// Span highlighting is explicitly "optionally" in the spec and skipped:
// GeneratedAnswer doesn't currently track which substring of a cited
// passage the answer actually drew from, so highlighting would mean
// guessing, not something real to display -- a reasonable future
// candidate if the generation contract grows a span field.
export default function SourcePanel({ response }: SourcePanelProps) {
  if (response.status !== "success" || response.source_citations.length === 0) return null;

  return (
    <div className="rounded-xl border border-panelBorder bg-panel p-5">
      <div className="mb-3 text-xs font-semibold uppercase tracking-widest text-muted">
        Sources ({response.source_citations.length})
      </div>
      <ul className="space-y-3">
        {response.source_citations.map((citation) => (
          <li key={citation.chunk_id} className="rounded-lg border border-panelBorder bg-ink/40 px-4 py-3">
            <p className="text-sm leading-relaxed text-white/80">{citation.text}</p>
            <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-muted">
              <span className="uppercase tracking-wide">{citation.language}</span>
              <span>·</span>
              <span>{citation.chunk_strategy.replace(/_/g, " ")}</span>
              <span>·</span>
              <span className="font-mono" title={citation.chunk_id}>
                {citation.chunk_id}
              </span>
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
