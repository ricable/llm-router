"""
FastAPI application – OpenAI-compatible HTTP gateway.

Endpoints:
  POST /v1/chat/completions   OpenAI-compatible chat endpoint
  POST /v1/router/retrain     Trigger Phase 4 retraining on recent logs
  POST /v1/router/rating      Submit a user rating for a request
  GET  /v1/router/stats       Per-model aggregate statistics
  GET  /health                Liveness probe
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .models import ChatCompletionRequest, RoutingPhase
from .router import HybridRouter

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ── Shared router instance (initialised at startup) ───────────────────────────

_router: Optional[HybridRouter] = None


def _get_router() -> HybridRouter:
    assert _router is not None, "Router not initialised"
    return _router


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _router
    phase_str = os.environ.get("ROUTER_PHASE", "rules")
    try:
        phase = RoutingPhase(phase_str)
    except ValueError:
        logger.warning("Unknown ROUTER_PHASE=%r; defaulting to 'rules'.", phase_str)
        phase = RoutingPhase.RULES

    enable_cascade = os.environ.get("ROUTER_ENABLE_CASCADE", "false").lower() == "true"

    _router = HybridRouter(phase=phase, enable_cascade=enable_cascade)
    logger.info("HybridRouter started (phase=%s, cascade=%s).", phase.value, enable_cascade)
    yield
    logger.info("HybridRouter shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="LLM Hybrid Router",
    description=(
        "Intelligent routing between Gemma 4 (local) and Qwen 3.6 (frontier) "
        "with four configurable routing phases."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / response schemas ────────────────────────────────────────────────

class RatingRequest(BaseModel):
    request_id: str
    rating: int = Field(ge=1, le=5)


class RetrainRequest(BaseModel):
    n_samples: int = Field(default=5_000, ge=50, le=100_000)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> dict[str, Any]:
    """
    OpenAI-compatible chat completion endpoint.
    Routes the request to the optimal model based on the active phase.

    Non-standard extension: the response includes a ``_router`` key with
    routing metadata (selected model, phase, reasoning, etc.).
    """
    router = _get_router()
    try:
        return router.chat(request)
    except Exception as exc:
        logger.exception("Chat completion failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/v1/router/retrain")
async def retrain(req: RetrainRequest) -> dict[str, Any]:
    """
    Trigger Phase 4 retraining on the most recent *n_samples* logged requests.
    Returns training summary.
    """
    router = _get_router()
    try:
        return router.retrain(n_samples=req.n_samples)
    except Exception as exc:
        logger.exception("Retrain failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/v1/router/rating")
async def submit_rating(req: RatingRequest) -> dict[str, Any]:
    """Submit a 1–5 star user rating for a completed request."""
    router = _get_router()
    success = router._pipeline.update_rating(req.request_id, req.rating)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Request ID {req.request_id!r} not found.",
        )
    return {"status": "ok", "request_id": req.request_id, "rating": req.rating}


@app.get("/v1/router/stats")
async def router_stats() -> list[dict[str, Any]]:
    """Return per-model aggregate statistics (success rate, latency, etc.)."""
    return _get_router().stats()


# ── CLI entry point ───────────────────────────────────────────────────────────

def start() -> None:
    """Programmatic entry point for the CLI script ``llm-router``."""
    import uvicorn

    uvicorn.run(
        "llm_router.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8080")),
        reload=os.environ.get("RELOAD", "false").lower() == "true",
        log_level="info",
    )


if __name__ == "__main__":
    start()
