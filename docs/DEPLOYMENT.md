# Deployment Runbook — Qdrant Cloud + Render + Vercel

Everything in this file is a manual step in your own accounts. The repo
side (Dockerfile, `railway.json`, `.gitignore`/`.dockerignore`, frontend
build) is already done and verified — see `PROGRESS.md`'s Phase 14
section for exactly what was checked and how. This document is the
**order-dependent** part: several of these steps will fail or silently
misconfigure if done out of order.

## 0. Before you start

- Real MSMARCO-XI data has not been downloaded yet (still the synthetic
  dev sample — see `PROGRESS.md`'s Phase 1 action item). You can follow
  this whole runbook with synthetic data to prove the deployment
  pipeline works end-to-end, then re-run step 3 with real data before
  final submission. Don't skip that re-run.

## 1. Qdrant Cloud

1. Create a cluster at https://cloud.qdrant.io. Note the **cluster URL**
   (looks like `https://xxxxxxxx-xxxx-xxxx.us-east.aws.cloud.qdrant.io:6333`)
   and generate an **API key**.
2. Do **not** run `scripts/build_index.py` yet — it needs the embeddings
   from step 3 to exist first.

## 2. Build embeddings locally (or wherever you have HF/model access)

```bash
python scripts/build_chunks.py      # already run; re-run only if using real data now
python scripts/build_embeddings.py  # requires EMBEDDING_PROVIDER's real model, not hashing_dev, for a real submission
```

## 3. Populate Qdrant Cloud

```bash
python scripts/build_index.py \
  --qdrant-url "https://xxxxxxxx-xxxx-xxxx.us-east.aws.cloud.qdrant.io:6333" \
  --qdrant-api-key "<your Qdrant Cloud API key>" \
  --recreate
```
Confirm the printed `collection count` matches your chunk count. This is
a one-time (or per-re-index) step from your machine — the backend host
never runs this itself.

## 4. Render (backend)

> Superseded from Railway mid-Phase-14: Railway's free trial expired and
> requires a paid plan to continue. `railway.json` is left in the repo
> (harmless, unused) in case of a future switch back — Render is the
> active target now. Same `backend/Dockerfile`, same `$PORT` handling
> fixed earlier this phase; only the platform-specific config file
> differs (`render.yaml` here vs. `railway.json`).

1. New → Blueprint → connect this GitHub repo. Render detects
   `render.yaml` at the repo root automatically.
2. Render will list the `voice-rag-goa-backend` service and prompt for
   every `sync: false` env var declared in `render.yaml` before it lets
   you deploy the Blueprint — fill these in at that prompt (same values
   as the Railway table below, nothing platform-specific about them):

   | Variable | Value |
   |---|---|
   | `QDRANT_URL` | the Cloud cluster URL from step 1 |
   | `QDRANT_API_KEY` | the Cloud API key from step 1 |
   | `EMBEDDING_PROVIDER` | already set to `hashing_dev` in `render.yaml` (not a `sync: false` prompt) — verified via `scripts/verify_qdrant_embedding_provider.py` against the real cluster; see `PROGRESS.md` §10. **Only change this if you rebuild the index with a real model** — and if you do, rebuild the index first, then change this, never the other way around |
   | `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL` | your generation provider |
   | `SARVAM_API_KEY` | if going live with real voice |
   | `BENCHMARK_API_KEY` | any secret string — required or `/api/benchmark` stays disabled (fails closed by design) |
   | `CORS_ALLOWED_ORIGINS` | placeholder for now — **must be updated in step 6** once the Vercel domain exists |

   `QDRANT_COLLECTION` and `RATE_LIMIT_PER_MINUTE` already have defaults
   baked into `render.yaml` (`voice_rag_chunks` / `60`) — override only
   if you used a different `--collection` in step 3.
3. Deploy the Blueprint. **Free plan spins down after inactivity** —
   the first request after idle will cold-start (several seconds) before
   `/api/health` responds. Not a bug; budget for it during any live demo.
4. Once live, hit `https://<your-service>.onrender.com/api/health` and
   confirm `"status": "ok"` with all `components[].healthy: true` — not
   just HTTP 200. A `"degraded"` status here is real and specific (see
   `ComponentStatus.detail`), not a false negative to ignore.
5. Note the Render public URL — needed next.

<details>
<summary>Railway instructions (kept for reference, not the active path)</summary>

1. New project → Deploy from GitHub repo → select this repo.
2. Railway auto-detects `railway.json` at the repo root — confirms
   `Using detected Dockerfile` pointing at `backend/Dockerfile` with
   repo root as build context. Do not override Root Directory for this
   service.
3. Set the same env vars as the Render table above via Railway's
   Variables UI. Do **not** set `PORT` yourself — Railway injects it.
4. Deploy, confirm `/api/health` on the `*.up.railway.app` URL.

</details>

## 5. Vercel (frontend)

1. New project → import this repo.
2. **Project Settings → General → Root Directory → `apps/web`.** This is
   the one setting that makes the monorepo layout work — there is no
   committed config file for it (confirmed: Vercel's own docs put this
   in dashboard settings, not `vercel.json`, for a self-contained
   subfolder app like this one).
3. Framework preset should auto-detect as Next.js once Root Directory is
   set. Leave build/output commands as default.
4. **Project Settings → Environment Variables**, add
   `NEXT_PUBLIC_API_BASE_URL` = the Render URL from step 4.5, **before**
   the first deploy/build — confirmed this session that Next.js inlines
   `NEXT_PUBLIC_*` values into the client bundle at build time; adding it
   after a build has already run means redeploying, not just restarting.
5. Deploy. Note the resulting `*.vercel.app` domain (or your custom
   domain if attached).

## 6. Close the loop: CORS

Go back to Render → the backend service's `CORS_ALLOWED_ORIGINS`
variable → set it to the real Vercel domain from step 5
(`https://your-project.vercel.app`, comma-separated if you also want a
custom domain). Redeploy the backend. Without this, the browser will
block every request client-side with a CORS error that never even
reaches the backend's own logs (`main.py`'s own comment on why this bit
this project before, during Phase 11).

## 7. Production smoke test (Section 20's own requirement)

Open the real Vercel URL in an actual browser (not curl — curl doesn't
enforce CORS, so it can pass while a real browser fails):
- Confirm the page loads and "HOLD TO SPEAK" / text query box render.
- Submit a real text query, confirm a grounded answer with sources comes
  back.
- Check the expandable latency/technical panel shows live `/api/metrics`
  percentiles, not zeros/nulls.
- If testing voice: confirm microphone permission prompt and a real
  round trip.

This step still needs a real browser and hasn't been done as of this
runbook being written — flagged the same way the standing Phase 11 item
already is in `PROGRESS.md`.
