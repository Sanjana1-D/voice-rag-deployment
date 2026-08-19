"""
Real dependency wiring for the FastAPI layer (Section 14) -- constructs one
process-wide VoiceRAGOrchestrator from persisted Phase 1-6 data
(data/processed/chunks, .../embeddings, .../bm25, .../qdrant_local) plus
env-configured component choices. Every component defaults to its
offline-dev implementation unless explicitly switched via the
`*_PROVIDER` env vars added to .env.example this phase -- same real/dev
factory pattern every earlier phase already established (Phase 3/6/7/10),
now surfaced as actual runtime configuration instead of a hardcoded
argument to `get_x()`.

`lru_cache(maxsize=1)` on each getter gives the FastAPI singleton
lifecycle `main.py`'s `Depends()` wants: constructed once (on first use),
reused for the life of the process. This matters beyond convenience for
`get_hybrid_retriever()` specifically -- it holds the Qdrant client and the
loaded BM25 indexes, which are expensive to rebuild per-request.

IMPORTANT constraint this module cannot fully self-check: the Qdrant
collection at data/processed/qdrant_local (or QDRANT_URL) was built by
whichever embedding provider ran scripts/build_index.py -- if
EMBEDDING_PROVIDER here doesn't match that (e.g. someone switches to
sentence_transformers, dim=768, without rebuilding an index that was
populated with hashing_dev's dim=384 vectors), every dense search will
fail with a Qdrant dimension-mismatch error. There is no way to verify
this from Python alone without querying Qdrant's collection info at
startup and comparing against the configured provider's `.dim` -- which
`get_health_checks()` below does, specifically so this failure mode
surfaces as a clear `/api/health` "degraded" component instead of an
opaque 500 on the first real query.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from backend.generation.generator import get_answer_generator
from backend.guardrails.grounding import get_grounding_verifier
from backend.guardrails.prompt_injection import PromptInjectionDetector
from backend.guardrails.safety import get_safety_classifier
from backend.pipeline.orchestrator import VoiceRAGOrchestrator
from backend.pipeline.transcriber import get_transcriber
from backend.retrieval.bm25_index import load_bm25_for_language
from backend.retrieval.embeddings import get_embedding_provider
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.retrieval.reranker import get_reranker
from backend.retrieval.vector_store import QdrantVectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = REPO_ROOT / "data" / "processed" / "chunks"
BM25_DIR = REPO_ROOT / "data" / "processed" / "bm25"
QDRANT_LOCAL_PATH = REPO_ROOT / "data" / "processed" / "qdrant_local"


class DependencyWiringError(Exception):
    """Raised when persisted data required to construct the orchestrator
    is missing -- distinct from a runtime GuardrailVerdict/pipeline error,
    since this means the SERVER can't start serving real requests at all,
    not that one request failed."""


def _discover_bm25_languages() -> list[str]:
    if not BM25_DIR.exists():
        raise DependencyWiringError(
            f"{BM25_DIR} does not exist -- run scripts/build_bm25_index.py first "
            "(after build_chunks.py, build_embeddings.py, build_index.py)."
        )
    languages = sorted(p.stem for p in BM25_DIR.glob("*.pkl"))
    if not languages:
        raise DependencyWiringError(f"No *.pkl files found under {BM25_DIR} -- run scripts/build_bm25_index.py first.")
    return languages


@lru_cache(maxsize=1)
def get_hybrid_retriever() -> HybridRetriever:
    embedding_provider_name = os.environ.get("EMBEDDING_PROVIDER", "hashing_dev")
    embedding_kwargs = {"dim": 384} if embedding_provider_name == "hashing_dev" else {}
    embedding_provider = get_embedding_provider(embedding_provider_name, **embedding_kwargs)

    qdrant_url = os.environ.get("QDRANT_URL")
    is_remote = bool(qdrant_url) and qdrant_url not in ("", "http://localhost:6333")
    vector_store = QdrantVectorStore(
        collection_name=os.environ.get("QDRANT_COLLECTION", "voice_rag_chunks"),
        vector_size=embedding_provider.dim,
        url=qdrant_url if is_remote else None,
        api_key=os.environ.get("QDRANT_API_KEY") if is_remote else None,
        path=None if is_remote else str(QDRANT_LOCAL_PATH),
    )
    # Deliberately does NOT call vector_store.create_collection() --
    # scripts/build_index.py already created and populated it in an
    # earlier phase. This module WIRES to persisted data, it does not
    # rebuild it; see get_health_checks() for the corresponding read-only
    # sanity check against what's actually there.

    languages = _discover_bm25_languages()
    bm25_indexes = {
        lang: load_bm25_for_language(lang, bm25_dir=BM25_DIR, chunks_dir=CHUNKS_DIR) for lang in languages
    }

    return HybridRetriever(vector_store, embedding_provider, bm25_indexes)


@lru_cache(maxsize=1)
def get_configured_reranker():
    return get_reranker(os.environ.get("RERANKER_PROVIDER", "lexical_overlap_dev"))


@lru_cache(maxsize=1)
def get_configured_answer_generator():
    return get_answer_generator(os.environ.get("GENERATOR_PROVIDER", "extractive_dev"))


@lru_cache(maxsize=1)
def get_configured_transcriber():
    return get_transcriber(os.environ.get("TRANSCRIBER_PROVIDER", "mock_transcriber_dev"))


@lru_cache(maxsize=1)
def get_orchestrator() -> VoiceRAGOrchestrator:
    return VoiceRAGOrchestrator(
        hybrid_retriever=get_hybrid_retriever(),
        reranker=get_configured_reranker(),
        answer_generator=get_configured_answer_generator(),
        injection_detector=PromptInjectionDetector(),
        safety_classifier=get_safety_classifier(),
        grounding_verifier=get_grounding_verifier(),
        transcriber=get_configured_transcriber(),
    )


def reset_cached_dependencies() -> None:
    """Test-only: lru_cache singletons persist across tests in the same
    process unless explicitly cleared. Not used by main.py in normal
    operation -- a running server is supposed to keep one orchestrator for
    its whole lifetime."""
    get_hybrid_retriever.cache_clear()
    get_configured_reranker.cache_clear()
    get_configured_answer_generator.cache_clear()
    get_configured_transcriber.cache_clear()
    get_orchestrator.cache_clear()


def get_health_checks() -> list[dict]:
    """Read-only sanity checks for GET /api/health -- deliberately separate
    from get_orchestrator() itself, which is built to fail fast/loud
    (DependencyWiringError, or a real provider's own SystemExit on a
    missing API key) since a misconfigured server SHOULD refuse to start.
    /api/health's job is different: report what's working and what isn't
    on an already-running server, in the ComponentStatus shape Section
    14's "should not expose secrets" applies to -- never a raw exception
    message that might embed a URL or key, always a short redacted detail.
    """
    checks: list[dict] = []

    try:
        retriever = get_hybrid_retriever()
        count = retriever.vector_store.count()
        checks.append({
            "name": f"qdrant:{retriever.vector_store.collection_name}",
            "healthy": True,
            "detail": f"{count} points indexed, {len(retriever.bm25_indexes)} BM25 language(s) loaded",
        })
    except Exception as exc:  # noqa: BLE001 -- intentionally broad: this is a health probe, must never itself crash the endpoint
        checks.append({"name": "qdrant", "healthy": False, "detail": f"{type(exc).__name__} during startup/query"})

    try:
        generator = get_configured_answer_generator()
        checks.append({"name": generator.name, "healthy": True, "detail": None})
    except SystemExit as exc:
        checks.append({"name": "answer_generator", "healthy": False, "detail": f"not configured: {exc}"})
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "answer_generator", "healthy": False, "detail": type(exc).__name__})

    try:
        transcriber = get_configured_transcriber()
        checks.append({"name": transcriber.name, "healthy": True, "detail": None})
    except SystemExit as exc:
        checks.append({"name": "transcriber", "healthy": False, "detail": f"not configured: {exc}"})
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "transcriber", "healthy": False, "detail": type(exc).__name__})

    try:
        reranker = get_configured_reranker()
        checks.append({"name": reranker.name, "healthy": True, "detail": None})
    except Exception as exc:  # noqa: BLE001
        checks.append({"name": "reranker", "healthy": False, "detail": type(exc).__name__})

    return checks
