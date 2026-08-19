**HH GOA 2026 --- SHORTLISTING TASK 2**

**VOICE-ENABLED RETRIEVAL-AUGMENTED GENERATION (RAG)**

*Complete Product, Architecture, Engineering & Submission Plan*

Prepared as the master implementation document

# 1. Executive Summary

The objective is to build a production-style, voice-enabled
Retrieval-Augmented Generation system for the HH Goa 2026 Shortlisting
Task 2. A user speaks a question; the system converts speech to text,
understands the language and query, retrieves relevant information from
the provided MSMARCO-XI dataset, generates an answer grounded in
retrieved context, verifies the answer, and returns the response through
a polished web interface.

The project will not be positioned as a generic voice chatbot. Its
differentiators will be: multilingual Indic voice interaction, multiple
intelligent chunking strategies, hybrid dense + sparse retrieval,
reranking, a structured orchestration harness, measurable latency, and
explicit guardrails that allow the system to refuse unsupported or
unsafe answers.

## 1.1 Core Product Promise

> VOICE → SPEECH-TO-TEXT → QUERY ROUTING → HYBRID RETRIEVAL → RERANKING
> → GROUNDED GENERATION → VERIFICATION → ANSWER

## 1.2 Primary Success Criteria

  -------------------------------------------------------------------------
  **Area**                **Target / Requirement**  **How We Demonstrate
                                                    It**
  ----------------------- ------------------------- -----------------------
  Speech-to-text          Sarvam or ElevenLabs;     Live voice demo +
                          planned: Sarvam           language indicator

  Chunking                Multiple non-naive        Four chunking
                          strategies                strategies + comparison

  Retrieval               Vector DB retrieval       Qdrant dense
                                                    retrieval + BM25 hybrid
                                                    search

  Latency                 Target under 200 ms for   P50/P70/P100 benchmark
                          measured pipeline         

  Harness                 Structured orchestration, Pipeline orchestrator +
                          retries, validation       structured output

  Guardrails              Off-topic, unsafe,        Refusal + grounding
                          hallucination/grounding   verifier
                          handling                  

  Submission              GitHub, live link, two    Final submission
                          videos, promotion         checklist
  -------------------------------------------------------------------------

# 2. Problem Statement

Traditional search and text-only RAG systems require users to type
questions and often fail when the retrieved context is weak or when the
model confidently generates information that is not supported by the
source material. The task asks us to solve this as an end-to-end voice
retrieval system while demonstrating engineering depth, retrieval
quality, low latency, reliability, and safety.

## 2.1 Problem We Are Solving

-   Enable natural voice questions instead of requiring typed queries.

-   Support Indian languages and multilingual/code-mixed interaction
    where supported by the chosen STT/model stack.

-   Retrieve relevant evidence from the provided dataset rather than
    relying on model memory.

-   Use intelligent indexing and chunking rather than a single
    fixed-size split.

-   Keep query-time retrieval and answer generation fast enough to
    target the stated latency requirement.

-   Know when not to answer when evidence is missing, irrelevant,
    unsafe, or insufficient.

-   Expose measurable engineering evidence rather than making
    unsupported performance claims.

## 2.2 What We Are NOT Building

-   A generic ChatGPT wrapper with a microphone.

-   A single fixed-size chunking script.

-   A vector database with no evaluation or retrieval strategy.

-   An answer generator that always produces an answer.

-   A fake latency dashboard with manually entered numbers.

-   A UI-first project where the underlying RAG system is weak.

# 3. Dataset & Knowledge Base

The task-provided dataset is AI4Bharat/MSMARCO-XI on Hugging Face. The
exact schema, number of records, language distribution, passage/query
fields, and metadata must be inspected from the supplied dataset before
implementation is finalized. We will not assume that its schema is
identical to another AI4Bharat dataset.

Dataset URL: https://huggingface.co/datasets/ai4bharat/MSMARCO-XI

## 3.1 Dataset Inspection Plan

1.  Download/load the dataset with the Hugging Face datasets library.

2.  Print dataset splits, row counts, feature names, data types, and
    sample records.

3.  Measure language distribution and identify available language
    metadata.

4.  Identify query, passage, answer, title, URL, relevance, ID, and
    other available fields.

5.  Detect duplicate passages, empty fields, unusually long passages,
    and malformed records.

6.  Determine how relevance labels should be used for retrieval
    evaluation.

7.  Save a reproducible dataset manifest so every team member indexes
    the same data.

## 3.2 Offline Data Pipeline

> RAW DATA → CLEANING → NORMALIZATION → CHUNKING → METADATA ENRICHMENT →
> EMBEDDINGS → INDEXING

Chunking, embedding generation, and index construction are offline
operations. They should not be repeated for every user request. This
distinction is essential for meeting the runtime latency target.

# 4. Proposed System Architecture

> USER VOICE\
> ↓\
> SARVAM STT\
> ↓\
> LANGUAGE + QUERY ROUTER\
> ↓\
> HYBRID RETRIEVAL\
> ├── Qdrant Dense Vector Search\
> └── BM25 Sparse Search\
> ↓\
> RRF / SCORE FUSION\
> ↓\
> RERANK TOP CANDIDATES\
> ↓\
> GROUNDED ANSWER GENERATION\
> ↓\
> GROUNDING / SAFETY / RELEVANCE GUARDRAILS\
> ├── PASS → ANSWER\
> └── FAIL → RETRY / REFUSE

## 4.1 Runtime Orchestrator

A central orchestrator will coordinate every stage. Each stage returns
structured data and timing metadata. The orchestrator validates inputs,
handles retries/timeouts, controls fallbacks, and produces a final
structured response.

> VoiceRAGOrchestrator\
> ├── validate_input()\
> ├── transcribe()\
> ├── detect_language()\
> ├── classify_query()\
> ├── retrieve_dense()\
> ├── retrieve_bm25()\
> ├── fuse_results()\
> ├── rerank()\
> ├── generate_answer()\
> ├── verify_grounding()\
> ├── apply_guardrails()\
> └── return_structured_response()

# 5. Technology Stack

  -----------------------------------------------------------------------
  **Layer**               **Planned Technology**  **Purpose**
  ----------------------- ----------------------- -----------------------
  Frontend                Next.js + TypeScript    Web application and
                                                  production UI

  Styling                 Tailwind CSS            Responsive interface

  Motion                  Framer Motion           Subtle interaction and
                                                  pipeline transitions

  Backend                 FastAPI + Python        RAG APIs and
                                                  orchestration

  Speech-to-text          Sarvam Saaras           Voice transcription

  Dataset                 Hugging Face datasets   Loading and
                                                  preprocessing
                                                  MSMARCO-XI

  Embeddings              Multilingual embedding  Semantic vector
                          model                   representations

  Vector DB               Qdrant                  Dense retrieval +
                                                  metadata filtering

  Sparse retrieval        BM25                    Keyword/exact-term
                                                  retrieval

  Fusion                  Reciprocal Rank Fusion  Combine dense and
                          / score fusion          sparse candidates

  Reranking               Multilingual reranker   Improve top-k relevance

  Generation              Low-latency LLM         Grounded answer
                          selected after          generation
                          benchmark               

  Evaluation              Python benchmark        Latency and retrieval
                          harness                 evaluation

  Deployment              Vercel + low-latency    Public production
                          Python host + Qdrant    deployment

  Version control         Git + GitHub            Collaboration and
                                                  submission
  -----------------------------------------------------------------------

**NOTE:** The exact embedding, reranker, and generation model should be
finalized after measuring quality, latency, language support, and
deployment constraints. We should prefer models that can run with low
latency and avoid unnecessary network hops.

# 6. Chunking Strategy --- Core Differentiator

The task explicitly rejects a single naive fixed-size chunking approach.
Our indexing system will support multiple chunking strategies and
preserve the strategy used as metadata. We will benchmark retrieval
quality and storage cost before selecting the production configuration.

## 6.1 Strategy A --- Semantic / Paragraph-Aware Chunking

-   Start from paragraph and sentence boundaries.

-   Use semantic similarity between adjacent units to identify topic
    shifts.

-   Avoid splitting a sentence or logical statement in the middle.

-   Store chunk boundaries and strategy metadata.

## 6.2 Strategy B --- Sentence-Window Chunking

-   Keep a target sentence plus nearby sentences as contextual windows.

-   Useful when the answer depends on surrounding context.

-   Overlap is controlled by sentence count rather than arbitrary
    characters.

## 6.3 Strategy C --- Metadata-Aware Chunking

-   Keep title, language, source, passage ID, URL, query ID, relevance
    information, and chunk position where available.

-   Use metadata filters during retrieval when appropriate.

-   Make each chunk traceable back to its source passage.

## 6.4 Strategy D --- Multi-Scale Chunking

-   Create small, medium, and larger representations of a passage.

-   Small chunks improve precise fact retrieval.

-   Medium chunks balance context and precision.

-   Large chunks preserve broader context.

-   Retrieval can choose the most useful granularity.

## 6.5 Chunk Metadata

> {\
> \"chunk_id\": \"\...\",\
> \"passage_id\": \"\...\",\
> \"language\": \"\...\",\
> \"title\": \"\...\",\
> \"url\": \"\...\",\
> \"chunk_strategy\": \"semantic\",\
> \"chunk_position\": 2,\
> \"text\": \"\...\"\
> }

# 7. Retrieval Architecture

The production retriever will use hybrid search. Dense retrieval
captures semantic similarity even when query wording differs from the
passage. BM25 handles exact terms, names, entities, numbers, and lexical
matches. The candidate lists will be fused before reranking.

> QUERY → Dense Top-K + BM25 Top-K → RRF / SCORE FUSION → Top-N
> Candidates → RERANKER → Top-5 Evidence

## 7.1 Qdrant

-   Store embeddings with searchable payload metadata.

-   Create indexes for frequently used metadata filters.

-   Retrieve a small candidate set to reduce query-time work.

-   Keep the collection pre-built and warmed where possible.

## 7.2 BM25

-   Maintain a sparse lexical index over the same chunk corpus.

-   Use it especially for exact phrases, names, terminology, and
    identifiers.

-   Normalize query text consistently with the indexing pipeline.

## 7.3 Fusion

The initial plan is Reciprocal Rank Fusion (RRF), because it combines
ranking signals without requiring the dense and sparse systems to have
directly comparable score scales.

## 7.4 Reranking

-   Take the fused top-N candidates.

-   Run a multilingual or appropriate cross-encoder reranker.

-   Keep only the strongest evidence passages for the generator.

-   Benchmark reranker latency so it does not undermine the latency
    target.

# 8. Speech-to-Text

Planned provider: Sarvam. Sarvam is selected because this is an
India-focused task and the system should demonstrate strong
Indian-language voice interaction. The implementation should use the
appropriate Sarvam speech-to-text API for the chosen production flow,
with streaming considered where it improves perceived latency.

## 8.1 Voice Flow

> MICROPHONE → AUDIO CAPTURE → SARVAM STT → TRANSCRIPT + LANGUAGE →
> QUERY ROUTER

## 8.2 Voice UX

-   Press/hold or click-to-speak interaction.

-   Live recording indicator.

-   Transcribed text appears before or alongside retrieval.

-   Detected language is shown.

-   Clear error state if microphone permission or transcription fails.

-   Optional text input fallback for testing and accessibility.

# 9. Grounded Answer Generation

The answer generator receives only the retrieved evidence plus a strict
instruction to answer from that evidence. It should not be treated as an
unrestricted general-purpose assistant.

## 9.1 Structured Generation Contract

> {\
> \"answer\": \"\...\",\
> \"language\": \"\...\",\
> \"confidence\": 0.0,\
> \"grounded\": true,\
> \"should_answer\": true,\
> \"sources\": \[\"chunk_id_1\", \"chunk_id_2\"\]\
> }

The actual schema can be expanded after implementation. The important
principle is that the model response is validated rather than treated as
arbitrary text.

# 10. Guardrails & Failure Handling

The system must demonstrate that it knows when not to answer. Guardrails
will exist before generation, after retrieval, and after generation.

  -----------------------------------------------------------------------
  **Guardrail**           **Detection**           **Action**
  ----------------------- ----------------------- -----------------------
  Off-topic               Query not supported by  Refuse with transparent
                          corpus/retrieval        explanation

  Low retrieval           Weak top scores /       Do not generate
  confidence              insufficient evidence   unsupported answer

  Prompt injection        Instruction-like        Ignore injected
                          malicious input         instructions; follow
                                                  system policy

  Unsafe/inappropriate    Safety classifier/rules Refuse or provide safe
                                                  handling

  Ungrounded answer       Evidence/claim          Regenerate or refuse
                          verification fails      

  Service failure         Timeout/API/network     Retry, fallback, or
                          error                   clear error

  Invalid input           Malformed request/audio Return structured
                                                  validation error
  -----------------------------------------------------------------------

## 10.1 Grounding Verification

> RETRIEVED EVIDENCE\
> ↓\
> ANSWER GENERATION\
> ↓\
> CLAIM / EVIDENCE CHECK\
> ┌──┴───┐\
> PASS FAIL\
> ↓ ↓\
> ANSWER REGENERATE / REFUSE

**NOTE:** Thresholds for retrieval confidence and grounding should be
calibrated empirically on a validation set rather than chosen
arbitrarily.

# 11. Latency Engineering & Analytics

The task specifies a sub-200 ms target. We will optimize the query-time
pipeline aggressively and report latency honestly. Offline chunking and
index construction are excluded from runtime because they are performed
before users query the system.

## 11.1 Instrument Every Stage

> stt_ms\
> query_processing_ms\
> embedding_ms\
> dense_retrieval_ms\
> bm25_ms\
> fusion_ms\
> rerank_ms\
> generation_ms\
> grounding_ms\
> total_rag_ms\
> total_voice_to_answer_ms

## 11.2 Required Percentiles

-   P50 --- median latency.

-   P70 --- 70th percentile.

-   P100 --- maximum observed latency in the benchmark set.

-   Also report minimum, mean, and sample count for transparency.

## 11.3 Benchmark Method

8.  Prepare a representative query set containing multiple languages,
    easy questions, difficult questions, exact-term queries, and
    unsupported queries.

9.  Run at least 100 queries; preferably 200+ for a stronger report.

10. Warm services before the formal run and record cold-start behavior
    separately.

11. Record every pipeline stage for every query.

12. Calculate P50/P70/P100 from raw measurements.

13. Store benchmark results as JSON/CSV so results are reproducible.

14. Display the final measured values in the UI and README.

**NOTE:** Never invent latency numbers. The final submission should
contain only measured values from the deployed or explicitly documented
benchmark environment.

# 12. Evaluation Plan

## 12.1 Retrieval Metrics

-   Recall@K --- whether relevant evidence appears in the retrieved set.

-   MRR@K --- how high the first relevant result appears.

-   Precision@K where useful.

-   Chunk-strategy comparison to justify the final indexing design.

## 12.2 Generation / Safety Metrics

-   Grounded answer rate.

-   Unsupported-answer/refusal accuracy.

-   Off-topic refusal accuracy.

-   Structured-output validity rate.

-   End-to-end success rate.

## 12.3 Ablation Experiments

To demonstrate engineering thought, compare:

  -----------------------------------------------------------------------
  **Experiment**                      **What It Shows**
  ----------------------------------- -----------------------------------
  Dense only                          Baseline semantic retrieval

  BM25 only                           Lexical baseline

  Dense + BM25                        Hybrid benefit

  Hybrid + reranker                   Reranking benefit

  Single chunk strategy               Baseline chunking

  Multi-strategy chunking             Chunking improvement

  Guardrails off/on                   Safety and groundedness improvement
  -----------------------------------------------------------------------

# 13. Harness / Orchestration Design

The system will be implemented as a pipeline with explicit stage
contracts. This is required to demonstrate that the project is more than
a single prompt-in/text-out call.

## 13.1 Reliability Features

-   Request validation.

-   Timeouts for external services.

-   Limited retries with exponential backoff.

-   Fallback behavior when a non-critical component fails.

-   Structured logs with request ID.

-   Per-stage timing.

-   Final response schema validation.

-   Graceful refusal when evidence is insufficient.

## 13.2 Example Execution

> Request ID\
> ↓\
> Validate audio/query\
> ↓\
> STT\
> ↓\
> Language + intent routing\
> ↓\
> Dense + BM25 retrieval\
> ↓\
> Fusion + reranking\
> ↓\
> Evidence sufficiency check\
> ↓\
> Generation\
> ↓\
> Grounding verification\
> ↓\
> Structured response

# 14. Backend API Plan

  -----------------------------------------------------------------------
  **Endpoint**                        **Purpose**
  ----------------------------------- -----------------------------------
  POST /api/voice/query               Accept voice input and return
                                      complete response

  POST /api/text/query                Text fallback and benchmarking

  GET /api/health                     Service health check

  GET /api/metrics                    Non-sensitive aggregate
                                      latency/usage metrics

  POST /api/benchmark                 Optional protected endpoint for
                                      evaluation runs
  -----------------------------------------------------------------------

Exact endpoint naming can change during implementation. API responses
should be versioned/structured and should not expose secrets or internal
infrastructure details.

# 15. UI/UX Design

The UI should communicate that this is a voice intelligence/retrieval
product. It should be visually polished but not over-animated. The user
should always understand what the system heard, what it found, and why
it answered.

## 15.1 Main Screen

> ┌─────────────────────────────────────────────────┐\
> │ VOICE RAG 82 ms │\
> │ Ask the knowledge base │\
> │ │\
> │ ◉ │\
> │ HOLD TO SPEAK │\
> │ │\
> │ Transcript: │\
> │ "ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?" │\
> │ │\
> │ ✓ Kannada ✓ Retrieved ✓ Grounded │\
> │ │\
> │ ANSWER │\
> │ ಭಾರತ ದೇಶದ ರಾಜಧಾನಿ ನವದೆಹಲಿ. │\
> │ │\
> │ Sources 3 Confidence 94% │\
> └─────────────────────────────────────────────────┘

## 15.2 UI States

-   Idle --- microphone CTA.

-   Listening --- animated recording state.

-   Transcribing --- transcript loading state.

-   Searching --- retrieval pipeline progress.

-   Generating --- answer generation state.

-   Verified --- final answer + sources.

-   Refused --- clear explanation that evidence is insufficient.

-   Error --- recoverable service/microphone/network error.

## 15.3 Source Panel

-   Show top supporting passages.

-   Show title/source metadata when available.

-   Show a chunk identifier for traceability.

-   Optionally highlight the relevant evidence span.

-   Do not overwhelm the user with all retrieved candidates.

## 15.4 Latency / Technical Panel

-   Expandable developer view.

-   Stage timings.

-   P50/P70/P100 benchmark summary.

-   Retrieval count and reranking count.

-   Grounding status.

-   This helps judges see the engineering depth.

# 16. Repository Structure

> voice-rag-goa/\
> ├── apps/\
> │ └── web/\
> │ ├── components/\
> │ ├── app/\
> │ └── lib/\
> ├── backend/\
> │ ├── api/\
> │ ├── pipeline/\
> │ ├── chunking/\
> │ ├── retrieval/\
> │ ├── guardrails/\
> │ └── evaluation/\
> ├── scripts/\
> │ ├── download_dataset.py\
> │ ├── inspect_dataset.py\
> │ ├── build_chunks.py\
> │ ├── build_embeddings.py\
> │ └── build_index.py\
> ├── tests/\
> ├── benchmark/\
> │ ├── queries.json\
> │ └── results.json\
> ├── docs/\
> ├── .env.example\
> ├── docker-compose.yml\
> ├── README.md\
> └── LICENSE

# 17. Secrets & Security

-   Never commit API keys.

-   Use environment variables and a .env.example containing variable
    names only.

-   Keep provider credentials server-side.

-   Apply request-size and audio-duration limits.

-   Do not expose internal API keys to the browser.

-   Validate uploaded audio and content types.

-   Add basic rate limiting on public endpoints.

-   Log request IDs and timings, not sensitive raw user audio unless
    explicitly required and consented.

# 18. Complete Implementation Roadmap

  -----------------------------------------------------------------------
  **Phase**                           **Deliverable**
  ----------------------------------- -----------------------------------
  Phase 0 --- Requirements & schema   Confirm task requirements; inspect
                                      exact MSMARCO-XI schema; decide
                                      evaluation split.

  Phase 1 --- Dataset pipeline        Download, clean, normalize,
                                      deduplicate, analyze
                                      language/metadata, save manifest.

  Phase 2 --- Chunking                Implement semantic,
                                      sentence-window, metadata-aware,
                                      and multi-scale strategies.

  Phase 3 --- Embedding/indexing      Generate multilingual embeddings;
                                      create Qdrant collection; build
                                      metadata indexes.

  Phase 4 --- Sparse retrieval        Build BM25 index; implement
                                      normalization and search.

  Phase 5 --- Hybrid retrieval        Implement dense + BM25 fusion;
                                      benchmark Recall/MRR.

  Phase 6 --- Reranking               Add reranker; benchmark quality vs
                                      latency.

  Phase 7 --- Answering               Implement grounded generation and
                                      structured response schema.

  Phase 8 --- Guardrails              Implement relevance, safety,
                                      injection, grounding, and refusal
                                      checks.

  Phase 9 --- Harness                 Add orchestration, retries,
                                      timeouts, structured logs, metrics,
                                      fallback.

  Phase 10 --- Voice                  Integrate Sarvam STT; add
                                      microphone UX and language display.

  Phase 11 --- Frontend               Build polished responsive UI,
                                      source panel, status pipeline,
                                      latency panel.

  Phase 12 --- Evaluation             Run 100--500 query benchmark;
                                      calculate P50/P70/P100 and
                                      retrieval/grounding metrics.

  Phase 13 --- Optimization           Remove bottlenecks; cache/warm
                                      services; reduce network hops; tune
                                      top-k and reranker.

  Phase 14 --- Deployment             Deploy frontend/backend/vector DB;
                                      verify environment variables and
                                      production health.

  Phase 15 --- Final QA               Test browsers, microphones,
                                      multilingual queries, failures,
                                      unsupported questions, and mobile.

  Phase 16 --- Submission             Finalize GitHub, live URL, two
                                      videos, promotion posts, and form.
  -----------------------------------------------------------------------

# 19. Team Work Allocation

  -----------------------------------------------------------------------
  **Workstream**                      **Responsibilities**
  ----------------------------------- -----------------------------------
  RAG / ML                            Dataset analysis, chunking,
                                      embeddings, retrieval, reranking,
                                      evaluation

  Backend                             FastAPI, orchestrator, APIs,
                                      retries, guardrails, observability

  Frontend                            Voice UI, states, source cards,
                                      latency dashboard, responsive
                                      design

  Infra / Deployment                  Qdrant, hosting, environment
                                      variables, monitoring, performance

  QA / Benchmark                      Test queries, latency runs,
                                      retrieval metrics, failure testing

  Media / Submission                  Process recording, demo recording,
                                      social promotion, final form
  -----------------------------------------------------------------------

These roles can overlap. Every member should understand the final
architecture so the process video reflects genuine collaboration.

# 20. Testing Strategy

-   Unit tests for chunking boundaries and metadata preservation.

-   Retrieval tests against known relevant passages.

-   API contract tests.

-   Guardrail tests for off-topic and unsupported queries.

-   Prompt-injection tests.

-   Grounding tests with intentionally misleading contexts.

-   Speech transcription tests across supported languages.

-   Latency regression tests.

-   Production smoke tests after deployment.

# 21. Demo Video Plan --- 90 Seconds

  -----------------------------------------------------------------------
  **Time**                            **Content**
  ----------------------------------- -----------------------------------
  0--10s                              Problem + one-line
                                      architecture/value proposition.

  10--30s                             Live Kannada voice query →
                                      transcription → retrieval →
                                      verified answer.

  30--45s                             Second Indian language query,
                                      showing multilingual capability.

  45--60s                             Unsupported/off-topic question →
                                      system refuses instead of
                                      hallucinating.

  60--75s                             Show retrieval evidence, grounding
                                      status, and latency metrics.

  75--90s                             Show architecture, GitHub, live
                                      system, and final result.
  -----------------------------------------------------------------------

# 22. Team/Process Video Plan --- 90 Seconds

The process video must show the team working, not simply the finished
product. Record authentic development evidence:

-   Dataset inspection.

-   Architecture discussion.

-   Chunking experiments.

-   Retrieval/debugging.

-   Benchmark runs.

-   Latency optimization.

-   Frontend/backend integration.

-   Deployment/testing.

-   Final team coordination.

The story should be: problem → experiments → failures → improvements →
final system.

# 23. Promotion & Submission Requirements

-   GitHub repository link.

-   Live working link.

-   Team/process video --- 90 seconds.

-   Demo video --- actual end-to-end product.

-   Both videos uploaded to Instagram, X, and LinkedIn by every
    individual team member.

-   At least one Instagram account must be public.

-   Every post on every platform by every member must include #RAGInGoa.

-   Submit the final Google Form only after all assets and links are
    verified.

Submission form: https://forms.gle/MNvCjcv23Hn2Eeu58

# 24. Final Pre-Submission Checklist

-   Exact MSMARCO-XI schema inspected and documented.

-   Dataset preprocessing is reproducible.

-   Multiple chunking strategies are implemented.

-   Chunk metadata is preserved.

-   Embeddings are indexed.

-   Qdrant retrieval works in production.

-   BM25 retrieval works.

-   Hybrid fusion works.

-   Reranking works.

-   Sarvam voice-to-text works.

-   Text fallback works.

-   Grounded generation works.

-   Off-topic refusal works.

-   Low-evidence refusal works.

-   Prompt-injection handling works.

-   Grounding verification works.

-   Retries and timeouts work.

-   Structured API responses validate correctly.

-   Per-stage latency is recorded.

-   P50/P70/P100 are calculated from a reasonable test set.

-   No latency numbers are fabricated.

-   Frontend is responsive.

-   Source evidence is visible.

-   Live deployment works.

-   API keys are not committed.

-   GitHub README contains architecture and measured results.

-   Demo video is \<= 90 seconds.

-   Process video is \<= 90 seconds.

-   Both videos are posted on Instagram, X, and LinkedIn by every team
    member.

-   #RAGInGoa is included in every required post.

-   At least one Instagram account is public.

-   Google Form has been checked once before final submission.

# 25. Risks & Mitigations

  -----------------------------------------------------------------------
  **Risk**                **Impact**              **Mitigation**
  ----------------------- ----------------------- -----------------------
  STT latency too high    End-to-end target       Streaming/short
                          missed                  utterances, benchmark
                                                  separately, optimize
                                                  network path

  Reranker too slow       Retrieval latency       Smaller candidate set,
                          increases               faster model, optional
                                                  rerank path

  LLM generation too slow 200 ms target missed    Low-latency model,
                                                  concise answers,
                                                  optimize network hops

  Weak multilingual       Poor Indic queries      Multilingual
  retrieval                                       embeddings +
                                                  language-aware
                                                  evaluation

  Dataset too large for   Slow indexing           Offline batch indexing
  naive processing                                and incremental
                                                  pipelines

  Hallucination           Wrong answer            Strict context
                                                  prompting + grounding
                                                  verification + refusal

  Cold starts             P100 spikes             Warm services /
                                                  suitable hosting /
                                                  separate cold-start
                                                  metric

  Provider outage         Demo failure            Health checks, clear
                                                  fallback/error,
                                                  pre-demo verification

  Secrets leak            Security issue          Environment variables +
                                                  secret scanning
  -----------------------------------------------------------------------

# 26. Engineering Principles

-   Measure before optimizing.

-   Prefer evidence over assumptions.

-   Keep offline indexing separate from online query latency.

-   Use multiple retrieval signals rather than trusting one score.

-   Refuse when evidence is insufficient.

-   Make every answer traceable to source chunks.

-   Keep the UI simple enough for a judge to understand in seconds.

-   Treat benchmark numbers as first-class project artifacts.

-   Do not claim features or metrics that have not been tested.

-   Optimize for reliability and demonstrable engineering depth, not
    feature count.

# 27. Final Product Definition

The final submission will be a deployed multilingual voice RAG
application built around the task-provided MSMARCO-XI knowledge base.
Its core technical story is: intelligent offline chunking, multilingual
embeddings, hybrid dense+sparse retrieval, reranking, structured
orchestration, grounded generation, guardrails, and measured latency.
Its product story is: a user can simply speak a question and receive a
fast, evidence-backed answer while the system transparently shows what
it understood, what it retrieved, and whether the answer is grounded.

The project should be developed in the order defined in this document:
dataset first, retrieval second, generation and guardrails third, voice
integration fourth, UI fifth, benchmark and optimization sixth, and
submission/media last. This reduces the risk of spending time polishing
a frontend before the core system is reliable.
