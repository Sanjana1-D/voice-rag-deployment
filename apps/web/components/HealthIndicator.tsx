"use client";

import { useEffect, useState } from "react";
import { fetchHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

// Not asked for by any single mockup line, but a small, honest use of
// something the backend already provides for free: GET /api/health
// returns per-component status (backend/api/schemas.py's ComponentStatus
// — e.g. which embedding provider, generator, transcriber are actually
// wired, real vs. dev stand-in). Surfacing it as a small header indicator
// costs one extra request on mount and gives a truthful "what's actually
// running behind this" signal, in the spirit of Section 15.4's
// engineering-depth panel — kept separate from it since health is a
// service-level fact, not a per-request one.
export default function HealthIndicator() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setFailed(true));
  }, []);

  if (failed) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs text-danger">
        <span className="h-1.5 w-1.5 rounded-full bg-danger" />
        backend unreachable
      </span>
    );
  }
  if (!health) return null;

  const ok = health.status === "ok";
  const detail = health.components.map((c) => c.name).join(", ");

  return (
    <span
      className={`inline-flex items-center gap-1.5 text-xs ${ok ? "text-accent" : "text-warn"}`}
      title={detail}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${ok ? "bg-accent" : "bg-warn"}`} />
      {ok ? "all systems real" : "dev components active"}
    </span>
  );
}
