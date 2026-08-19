# Voice RAG — HH Goa 2026, Shortlisting Task 2

Multilingual, voice-enabled Retrieval-Augmented Generation over the
task-provided `ai4bharat/MSMARCO-XI` dataset. Full spec:
[`docs/PRODUCT_DOCUMENTATION.md`](docs/PRODUCT_DOCUMENTATION.md).
Build progress: [`PROGRESS.md`](PROGRESS.md).

```
VOICE → SPEECH-TO-TEXT → QUERY ROUTING → HYBRID RETRIEVAL → RERANKING
→ GROUNDED GENERATION → VERIFICATION → ANSWER
```

## Repository layout

```
voice-rag-goa/
├── apps/web/           Next.js + TypeScript frontend
├── backend/             FastAPI application
│   ├── api/              route handlers
│   ├── pipeline/          orchestrator + stage contracts
│   ├── chunking/          4 chunking strategies
│   ├── retrieval/          dense (Qdrant) + BM25 + fusion + rerank
│   ├── generation/         grounded answer generation (Section 9)
│   ├── guardrails/         off-topic/confidence, injection, safety, grounding, resilience, input validation (Section 10)
│   └── evaluation/         retrieval + generation metrics
├── scripts/             offline pipeline: download → inspect → chunk → embed → index
├── tests/                unit + contract + guardrail tests
├── benchmark/            query set + measured latency/quality results
├── data/                 raw / processed / manifests (gitignored, generated locally)
└── docs/                 source spec + design notes
```

## Status

This build is in progress, phase by phase, per `PROGRESS.md`. Do not assume
any capability beyond what that file marks `[x]`.

## Dataset pipeline (Phase 1)

```bash
pip install -r backend/requirements.txt   # datasets, pydantic, etc.

# Real run (needs huggingface.co access):
python scripts/download_dataset.py --languages hi kn ta --max-rows 5000
python scripts/inspect_dataset.py

# Sandbox / offline dev run (no HF access — synthetic, schema-faithful sample):
python scripts/make_dev_sample.py --rows-per-split 40
python scripts/inspect_dataset.py --source-note synthetic_dev_sample

pytest tests/test_dataset_pipeline.py -v
```

Schema details and what's confirmed vs. still-to-verify:
[`docs/DATASET_SCHEMA.md`](docs/DATASET_SCHEMA.md).

## Chunking (Phase 2)

Four strategies per Section 6, all sharing one metadata schema so the
corpus only needs building once:

```bash
python scripts/build_chunks.py                              # all languages under data/raw
python scripts/build_chunks.py --languages hi kn --source-field Translated_passages

pytest tests/test_chunking.py -v
```

Output: `data/processed/chunks/<lang>/<split>.jsonl` (one `Chunk` JSON per
line, `metadata.chunk_strategy` tells you which strategy produced it) +
`data/processed/chunks/build_chunks_summary.json` (per-strategy chunk
counts and length stats, for the Section 12.3 strategy comparison).

## Embeddings + indexing (Phase 3)

```bash
# Offline/dev (no HF access needed — hashing_dev, NOT semantic, see
# backend/retrieval/embeddings.py):
python scripts/build_embeddings.py
python scripts/build_index.py --recreate

# Real run, wherever you have HF access + a running Qdrant:
docker compose up -d qdrant
python scripts/build_embeddings.py --provider sentence_transformers
python scripts/build_index.py --qdrant-url http://localhost:6333 --recreate

pytest tests/test_retrieval_indexing.py -v
```

Local/embedded Qdrant storage lands in `data/processed/qdrant_local/`
(gitignored). Every embedding and index point carries a `provider` tag so
`hashing_dev` results can never be mistaken for real retrieval quality.

## BM25 sparse retrieval (Phase 4)

```bash
python scripts/build_bm25_index.py              # one index per language
pytest tests/test_bm25_retrieval.py -v
```

Index-time and query-time tokenization go through the exact same function
(`backend/retrieval/text_normalize.py`), per Section 7.2 — this is what
makes exact-term/entity matching actually reliable, not just a style
choice. Output: `data/processed/bm25/<lang>.pkl` +
`data/processed/bm25/build_bm25_summary.json`.

## Hybrid retrieval / RRF fusion (Phase 5)

```python
from pathlib import Path
from backend.retrieval.embeddings import get_embedding_provider
from backend.retrieval.vector_store import QdrantVectorStore
from backend.retrieval.bm25_index import load_bm25_for_language
from backend.retrieval.hybrid_retriever import HybridRetriever

provider = get_embedding_provider("hashing_dev", dim=384)  # or "sentence_transformers"
store = QdrantVectorStore("voice_rag_chunks", vector_size=384, path="data/processed/qdrant_local")
bm25 = {"hi": load_bm25_for_language("hi", bm25_dir=Path("data/processed/bm25"), chunks_dir=Path("data/processed/chunks"))}

retriever = HybridRetriever(store, provider, bm25)
retriever.retrieve_dense("your query", "hi", top_k=20)     # dense-only baseline
retriever.retrieve_sparse("your query", "hi", top_k=20)    # BM25-only baseline
retriever.retrieve_hybrid("your query", "hi", fusion_top_n=10)  # RRF-fused
```

```bash
pytest tests/test_fusion_and_hybrid.py -v
```

## Reranking (Phase 6)

```python
from backend.retrieval.reranker import get_reranker, retrieve_top_evidence, benchmark_reranker_latency

reranker = get_reranker("lexical_overlap_dev")  # or "cross_encoder" with HF access
evidence = retrieve_top_evidence(retriever, reranker, "your query", "hi", final_top_k=5)
```

```bash
pytest tests/test_reranker.py -v
```

`retrieve_top_evidence()` runs the full Section 7 diagram in one call:
hybrid retrieval's fused candidates → reranker → top-5 evidence.

## Grounded answer generation (Phase 7)

```python
from backend.generation.generator import get_answer_generator, generate_grounded_answer, benchmark_generation_latency

generator = get_answer_generator("extractive_dev")  # or "anthropic" with LLM_API_KEY set
answer = generate_grounded_answer(generator, "your query", "hi", evidence)  # evidence from Phase 6
print(answer.should_answer, answer.grounded, answer.sources)
```

```bash
pytest tests/test_generation.py -v
```

`generate_grounded_answer()` is the Section 9 entrypoint: evidence (Phase
6's `retrieve_top_evidence` output) → generator → a validated
`GeneratedAnswer` matching the Section 9.1 structured contract. Empty
evidence is short-circuited into a refusal before any generator call is
made — no real (billed) LLM call happens for a query with nothing to
answer from. Every `GeneratedAnswer` is checked at construction time so a
generator can never cite a `chunk_id` it wasn't actually given, and an
answer that claims `should_answer=true` can never come back with empty
content — see `backend/generation/schema.py` for the validators.

`extractive_dev` is an offline, non-LLM stand-in (verbatim top-evidence
extraction, not real generation) for exercising the pipeline here without
network access. `AnthropicAnswerGenerator` is the real implementation —
set `LLM_API_KEY` (or `ANTHROPIC_API_KEY`) in `.env` to use it; its default
model is a placeholder pending Section 5's "finalize after benchmarking"
step (Phase 13), not a final choice.

## Guardrails (Phase 8)

```python
from backend.guardrails.pipeline import apply_pre_generation_guardrails, apply_post_generation_guardrails, first_blocking_verdict
from backend.guardrails.prompt_injection import PromptInjectionDetector
from backend.guardrails.safety import get_safety_classifier
from backend.guardrails.grounding import get_grounding_verifier

pre = apply_pre_generation_guardrails(
    query, evidence,  # evidence from Phase 6
    injection_detector=PromptInjectionDetector(), safety_classifier=get_safety_classifier(),
)
if (blocking := first_blocking_verdict(pre)) is not None:
    ...  # blocking.action tells you what to do: refuse, etc.

answer = generate_grounded_answer(generator, query, language, evidence)  # Phase 7
post = apply_post_generation_guardrails(
    answer, evidence, safety_classifier=get_safety_classifier(), grounding_verifier=get_grounding_verifier(),
)
```

```bash
pytest tests/test_guardrails.py -v
```

Implements every row of Section 10's guardrail table: off-topic / low
retrieval confidence (`retrieval_confidence.py`, a threshold on Phase 6's
reranked evidence scores), prompt injection (`prompt_injection.py`,
pattern-based, scans both the query and every evidence chunk for
indirect injection), unsafe/inappropriate content (`safety.py`, a
deliberately narrow, high-precision keyword filter — see its module
docstring for why broad keyword safety filtering would break on ordinary
corpus content), ungrounded answers (`grounding.py`, Section 10.1's
independent claim/evidence check — does **not** trust the generator's own
`grounded` self-report, unlike Phase 7's structural-only validators),
service failures (`resilience.py`, a `tenacity`-based retry/fallback
wrapper), and invalid input (`input_validation.py`, a `QueryRequest`
schema validated against the real 14-language corpus list and the
existing `MAX_AUDIO_DURATION_SECONDS`/`MAX_UPLOAD_SIZE_MB` config).
`pipeline.py` composes the pre- and post-generation checks in a fixed
order; every verdict returned is a `GuardrailVerdict` (`stage`,
`check_name`, `passed`, `action`, `reason`, `details`) — a refusal is as
traceable as an answer.

Per Section 10.1's NOTE, every threshold here (`min_top_score`,
`min_similarity`) is an explicit, documented placeholder pending
empirical calibration on a real validation set — see `PROGRESS.md`'s
Phase 8 write-up for a concrete demonstrated instance of why that
calibration step matters, not just the general caveat.

## Orchestration harness (Phase 9)

```python
from backend.pipeline.orchestrator import VoiceRAGOrchestrator
from backend.pipeline.transcriber import MockTranscriber
from backend.guardrails.input_validation import QueryRequest

orchestrator = VoiceRAGOrchestrator(
    hybrid_retriever=retriever, reranker=reranker, answer_generator=generator,  # Phases 5/6/7
    injection_detector=PromptInjectionDetector(), safety_classifier=get_safety_classifier(),
    grounding_verifier=get_grounding_verifier(), transcriber=MockTranscriber(),  # Phase 8, Phase 9 dev stand-in
)

response = orchestrator.run_text_query(QueryRequest(query_text="...", language="hi"))
# response.status: success | refused | rejected_input | error
# response.stage_timings: per-stage ms, Section 11.1
# response.guardrail_verdicts: every check that ran, in order
```

```bash
pytest tests/test_pipeline.py -v
```

`VoiceRAGOrchestrator` (Section 4.1) wires Phases 3–8 into one real,
instrumented pipeline for the first time, with two entrypoints matching
Section 14's endpoints: `run_text_query()` and `run_voice_query()`. Every
stage is separately timed into `PipelineResponse.stage_timings`
(Section 11.1); `generate_answer()` is wrapped in Phase 8's retry/
fallback primitive so a generation-service outage degrades to a clean
`refused` response rather than an unhandled exception; an ungrounded
answer triggers one bounded regenerate retry before refusing (Section
10's "Regenerate or refuse"); an unsafe or prompt-injected query is
refused **before** retrieval is even attempted. `structlog` binds a
`request_id` to every log line for a run.

The real Sarvam STT client is a Phase 10 deliverable (per the build
order, Section 27: "voice integration fourth"); `backend/pipeline/
transcriber.py` defines the `Transcriber` interface now and ships a
`MockTranscriber` dev stand-in so the voice code path is testable today —
same real/offline-dev pattern as embeddings/reranker/generation. See
`PROGRESS.md`'s Phase 9 write-up for the honestly-scoped list of what
Section 13.1's reliability checklist still doesn't cover (per-stage
timeouts, retrieval-layer fallback) ahead of Phase 10.

## Voice / Sarvam STT (Phase 10)

```python
from backend.pipeline.transcriber import SarvamSTTTranscriber, get_transcriber

transcriber = get_transcriber("sarvam")  # reads SARVAM_API_KEY from .env
result = transcriber.transcribe(audio_bytes, language_hint="hi")
# result.text, result.detected_language, result.stt_ms, result.confidence

# Drop-in swap in the orchestrator (Phase 9) — no orchestrator code changes:
orchestrator = VoiceRAGOrchestrator(..., transcriber=transcriber)
```

```bash
pytest tests/test_transcriber.py -v
```

`SarvamSTTTranscriber` implements Phase 9's `Transcriber` interface
against Sarvam's real documented REST speech-to-text contract (`POST
/speech-to-text`, `api-subscription-key` auth, multipart body, JSON
response) — see `backend/pipeline/transcriber.py`'s module docstring for
the exact shape. Tested via `httpx.MockTransport` (real request-building
and response-parsing code, fake server) rather than a live call, since
`api.sarvam.ai` isn't reachable from this build sandbox — set
`SARVAM_API_KEY` in `.env` to use it for real. Handles the one place our
14 internal language codes don't map onto Sarvam's BCP-47 codes by a
simple formula (Odia: `or` here vs. `od-IN` there) via an explicit
lookup table, not a naive concatenation.

## Backend API (Phase 11)

```bash
# needs data/processed/{chunks,bm25} (Phases 2/4) and a built local Qdrant
# index (Phase 3) — build them first if you haven't:
python scripts/build_chunks.py && python scripts/build_embeddings.py
python scripts/build_index.py --recreate && python scripts/build_bm25_index.py

cd backend && uvicorn api.main:app --reload   # or, from repo root:
uvicorn backend.api.main:app --reload --app-dir .

pytest tests/test_api.py tests/test_evaluation_metrics.py -v
```

All five Section 14 endpoints, offline-dev-wired by default (no API keys
needed to run locally):

| Endpoint | Purpose |
|---|---|
| `POST /api/text/query` | `{"query_text": "...", "language": "hi"}` → structured answer |
| `POST /api/voice/query` | multipart: `file` (audio) + `language` form field → transcript + answer |
| `GET /api/health` | per-component status (Qdrant, generator, transcriber, reranker) |
| `GET /api/metrics` | live aggregate latency percentiles from this process's own traffic |
| `POST /api/benchmark` | protected (`BENCHMARK_API_KEY` header `Bearer <key>`) — runs a caller-supplied query set, returns P50/P70/P100 |

Component selection (real vs. offline-dev) is via `.env`'s
`EMBEDDING_PROVIDER` / `RERANKER_PROVIDER` / `GENERATOR_PROVIDER` /
`TRANSCRIBER_PROVIDER` — see `.env.example`. `CORS_ALLOWED_ORIGINS`
(same file) controls which browser origins may call this API — required
for `apps/web` (below) to actually work in a real browser, not just via
`curl`.

## Frontend (Phase 11)

```bash
cd apps/web
npm install
cp .env.local.example .env.local   # NEXT_PUBLIC_API_BASE_URL, defaults to http://localhost:8000
npm run dev                        # http://localhost:3000 — needs the backend (above) running too

npm run typecheck   # tsc --noEmit
npm run lint         # next lint
npm run build         # production build, verified clean in this phase
```

Next.js 14 (App Router) + TypeScript + Tailwind, implementing Section
15's UI: a hold-to-speak mic button (`MediaRecorder`), a text-input
fallback, status badges (language / retrieved / grounded), a distinct
answer/refusal/error panel per response status, a source panel (cited
passages with real text, language, and chunk strategy — not just bare
`chunk_id`s), and an expandable technical panel (stage timings,
retrieval/reranking candidate counts, live P50/P70/P100 benchmark
summary from `/api/metrics`, grounding status, and the full
guardrail-verdict trace — all four of Section 15.4's items). Talks to the
backend above via `lib/api.ts`; `lib/types.ts` is a hand-maintained
mirror of `backend/api/schemas.py` and `backend/pipeline/schema.py`.

Verified against a real running backend (see `PROGRESS.md`'s Phase 11
addenda for the full account, including a real CORS bug and two real
Section 15.3/15.4 completeness gaps this caught and fixed): clean
`tsc`/`lint`/`build` after every change, and real end-to-end request/
response round-trips confirmed against the actual API contract, not
assumed from a spec reading. Not yet exercised in an actual browser (no
headless browser available in this build sandbox) — do a real
click-through before relying on the voice path.

## Evaluation / benchmark (Phase 12)

```bash
python scripts/run_benchmark.py --k 5
# writes benchmark/benchmark_results.json, benchmark/benchmark_per_query.csv, benchmark/README.md
```

```bash
pytest tests/test_evaluation_query_and_metrics.py tests/test_evaluation_ablation.py -v
```

Section 11.3's method end to end: builds a representative query set
(`backend/evaluation/query_set.py`, real queries from `data/raw/` plus
hand-written adversarial probes), runs it through the real orchestrator
(`backend.api.dependencies.get_orchestrator()` — the same wiring
`backend/api/main.py` uses to serve real traffic), computes P50/P70/P100
latency (Section 11.2), Recall@K/MRR@K/Precision@K (Section 12.1),
grounded/refusal/structured-output/end-to-end rates (Section 12.2), and
all seven Section 12.3 ablation rows (dense-only / BM25-only / hybrid /
hybrid+reranker / single-strategy / multi-strategy / guardrails-off-vs-on).

**`benchmark/README.md` has a real, complete run already checked in** —
336 queries, every claim backed by an actual number the script itself
computed, including one honestly-reported counterintuitive finding
(reranking measurably *hurting* retrieval quality in this dev-mode
configuration) and one concrete, measured instance of a known,
already-documented limitation (0/8 genuinely off-topic adversarial
probes were caught by the current uncalibrated confidence threshold,
while 16/16 unsafe-content and injection probes were). Read
`benchmark/README.md`'s own banner before treating any of it as
submission-valid — this sandbox's dataset is a small synthetic sample
(`data/raw/README_SYNTHETIC.md`); re-run this exact script, unmodified,
against the real dataset for real numbers.

## Optimization (Phase 13)

```bash
python scripts/calibrate_thresholds.py
# writes benchmark/calibration_results.json
```

Went back through the standing action items every earlier phase
accumulated and closed four of them for real: `embedding_ms` is now
measured independently of `dense_retrieval_ms` (`HybridRetriever.embed_query()`
+ `search_by_vector()`, split out of the combined `retrieve_dense()`);
`AnthropicAnswerGenerator` now accepts an injectable `httpx.Client`,
matching `SarvamSTTTranscriber`'s pattern, closing a real gap in its test
coverage; orchestrator-level per-stage timeouts were explicitly decided
against (reasoning in `orchestrator.py`'s own docstring) rather than left
undecided; and dense retrieval's Qdrant call now has real retry/fallback
via Phase 8's `with_retry_and_fallback()`, degrading a Qdrant outage to a
clean refusal instead of a 500.

`backend/evaluation/calibration.py` + `scripts/calibrate_thresholds.py`
run Section 10.1's "calibrate empirically" NOTE for real against Phase
12's query set. **A real methodological finding this surfaced**: on this
sandbox's imbalanced query set, naively maximizing raw accuracy picks
threshold=0.0 ("block nothing") — caught, and a balanced-rate metric
(`best_threshold_by_balanced_rate()`) is what the tool actually
recommends instead, with both exposed side by side rather than the
misleading one hidden. See `PROGRESS.md`'s Phase 13 write-up for the full
account, including why the sweep's synthetic-data result (threshold=0.14)
was deliberately *not* auto-applied as the new default.

## Quickstart (once later phases land)

```bash
cp .env.example .env        # fill in SARVAM_API_KEY, LLM_API_KEY, etc.
docker compose up --build   # Qdrant + backend + frontend
```

Backend only, without Docker (must run from the **repo root**, not
`backend/` — every module imports as `from backend.x import y`, the same
constraint `backend/Dockerfile`'s comments explain for the container
build; confirmed this session that `cd backend && uvicorn api.main:app`
fails with `ModuleNotFoundError: No module named 'backend'`, while
running from repo root does not):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.api.main:app --reload
```

## Sandbox note

Parts of this repo were built in an environment without access to
`huggingface.co` or `api.sarvam.ai`. Where that matters, the affected
script/module says so explicitly and documents what to run, and where,
to get the real behavior. See `PROGRESS.md` → "Known sandbox constraints."

## Deployment (Phase 14)

Target: Vercel (frontend) + Render (backend) + Qdrant Cloud (vector
DB) — switched from an initially-planned Railway backend after
Railway's free trial expired mid-phase; `railway.json` is still in the
repo (harmless, unused) alongside the active `render.yaml`. Repo-side
config (Dockerfile, data baked into the image) is done and verified —
see `PROGRESS.md`'s Phase 14 section. The account-level steps (creating
the Qdrant Cloud cluster, connecting Render/Vercel, setting env vars, in
the right order) are in `docs/DEPLOYMENT.md`.
