interface TranscriptPanelProps {
  transcript: string;
}

// Section 15.1's mockup: 'Transcript: "ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?"' — shown
// "before or alongside retrieval" per Section 8.2. In this app's single
// synchronous request/response cycle (see page.tsx's comment on UI-state
// scoping), the transcript is only known once the full response returns,
// so "before retrieval" isn't literally achievable without a streaming
// API upgrade — it renders alongside the final answer instead, still
// satisfying "alongside retrieval."
export default function TranscriptPanel({ transcript }: TranscriptPanelProps) {
  return (
    <div className="rounded-xl border border-panelBorder bg-panel px-5 py-4">
      <div className="mb-1 text-xs font-semibold uppercase tracking-widest text-muted">Transcript</div>
      <p className="text-white/90">&ldquo;{transcript}&rdquo;</p>
    </div>
  );
}
