"""
HybridRouter – Main Orchestrator.

Ties together all four routing phases into a single entry point.

Pipeline per request:
  1. Extract signals    (signals.py)
  2. Select phase       (env/request hint or default config)
  3. Apply phase router (policy / semantic / cascade / learned)
  4. Call the model     (litellm.completion)
  5. Log the outcome    (logging_pipeline.py)
  6. Return response

Phases are composable:
  - "rules"    → Phase 1 only
  - "semantic" → Phase 2 with Phase 1 fallback
  - "cascade"  → Phase 1/2 decision + Phase 3 validation loop
  - "learned"  → Phase 4 ML decision + Phase 3 validation loop
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Optional

import litellm

from .cascade import CascadeRouter
from .learned import LearnedRouter
from .logging_pipeline import LoggingPipeline
from .models import (
    ChatCompletionRequest,
    DifficultyLevel,
    ModelTier,
    RequestLog,
    RoutingDecision,
    RoutingPhase,
)
from .policy import RuleBasedRouter
from .semantic import SemanticRouter
from .signals import extract_signals

logger = logging.getLogger(__name__)

# ── Model name resolution ─────────────────────────────────────────────────────

_DEFAULT_MODEL_MAP: dict[ModelTier, str] = {
    ModelTier.GEMMA_LOCAL: os.environ.get(
        "GEMMA_MODEL", "vllm/google/gemma-4-31b-it"
    ),
    ModelTier.GEMMA_LOCAL_VISION: os.environ.get(
        "GEMMA_VISION_MODEL", "vllm/google/gemma-4-31b-it"
    ),
    ModelTier.QWEN_FRONTIER: os.environ.get(
        "QWEN_MODEL", "openrouter/qwen/qwen3.6-plus-preview"
    ),
    ModelTier.CLAUDE_FALLBACK: os.environ.get(
        "CLAUDE_MODEL", "anthropic/claude-sonnet-4-6"
    ),
}


class HybridRouter:
    """
    Intelligent hybrid LLM router.

    Parameters
    ----------
    phase:
        Active routing phase.  Can be overridden per-request via
        ChatCompletionRequest.router_phase.
    model_map:
        Mapping from ModelTier to actual LiteLLM model strings.
    db_url:
        SQLAlchemy database URL for the logging pipeline.
    enable_cascade:
        When True, cascade validation is always applied after model selection
        regardless of the active routing phase.
    """

    def __init__(
        self,
        phase: RoutingPhase = RoutingPhase.RULES,
        model_map: Optional[dict[ModelTier, str]] = None,
        db_url: Optional[str] = None,
        enable_cascade: bool = False,
    ) -> None:
        self._phase = phase
        self._model_map = model_map or _DEFAULT_MODEL_MAP
        self._enable_cascade = enable_cascade

        # Instantiate all phase routers (lazy where possible)
        self._rules_router = RuleBasedRouter()
        self._semantic_router: Optional[SemanticRouter] = None
        self._learned_router: Optional[LearnedRouter] = None
        self._pipeline = LoggingPipeline(db_url or os.environ.get(
            "ROUTER_LOG_DB", "sqlite:///./router_logs.db"
        ))

        # Load utility weights from environment (Phase 4)
        self._alpha  = float(os.environ.get("ROUTER_UTILITY_ALPHA",  "0.6"))
        self._lambda = float(os.environ.get("ROUTER_UTILITY_LAMBDA", "0.2"))
        self._beta   = float(os.environ.get("ROUTER_UTILITY_BETA",   "0.2"))

    # ── Public API ────────────────────────────────────────────────────────────

    def chat(self, request: ChatCompletionRequest) -> dict[str, Any]:
        """
        Process a chat completion request end-to-end.

        Returns an OpenAI-compatible response dict plus router metadata in
        the ``_router`` key.
        """
        request_id = str(uuid.uuid4())
        t_start = time.perf_counter()

        messages_raw = request.messages_as_dicts()
        signals = extract_signals(messages_raw)

        # Allow per-request phase override
        active_phase = request.router_phase or self._phase

        # ── Routing decision ──────────────────────────────────────────────────
        decision = self._decide(active_phase, signals, messages_raw)
        model_str = self._model_map.get(decision.selected_model, decision.selected_model.value)

        logger.info(
            "request_id=%s phase=%s model=%s confidence=%.2f reason=%s",
            request_id, decision.phase.value, model_str,
            decision.confidence, decision.reasoning[:80],
        )

        # ── Execution (cascade or direct) ─────────────────────────────────────
        if self._enable_cascade or active_phase == RoutingPhase.CASCADE:
            cascade = CascadeRouter(max_escalations=2)
            result = cascade.execute(
                messages=messages_raw,
                signals=signals,
                initial_decision=decision,
                model_name_map=self._model_map,
            )
            content       = result["content"]
            model_used    = result["model_used"]
            cascaded      = result["cascaded"]
            cascade_reason = (
                result["cascade_steps"][-1][1].error if cascaded else None
            )
            latency_ms    = result["latency_ms"]
            usage         = result.get("usage", {})
            validation    = result["validation"]
        else:
            response = litellm.completion(
                model=model_str,
                messages=messages_raw,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                timeout=120,
            )
            content       = response.choices[0].message.content or ""
            model_used    = decision.selected_model
            cascaded      = False
            cascade_reason = None
            latency_ms    = (time.perf_counter() - t_start) * 1000
            usage         = {
                "prompt_tokens":     getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            }
            validation    = None

        # ── Logging ───────────────────────────────────────────────────────────
        log = RequestLog(
            request_id=request_id,
            task_type=signals.task_type,
            prompt_length=signals.context_size,
            modality=signals.modality,
            difficulty=signals.difficulty,
            failure_risk=signals.failure_risk,
            selected_model=model_used,
            phase_used=active_phase,
            routing_confidence=decision.confidence,
            latency_ms=latency_ms,
            output_length=len(content) // 4,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            validator_valid=validation.valid if validation else None,
            cascaded=cascaded,
            cascade_reason=cascade_reason,
        )
        self._pipeline.record(log)

        # ── Response assembly ─────────────────────────────────────────────────
        return {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion",
            "model": model_str,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": (
                    usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
                ),
            },
            # Non-standard extension: routing metadata
            "_router": {
                "request_id": request_id,
                "phase": active_phase.value,
                "selected_model": model_used.value,
                "routing_confidence": decision.confidence,
                "reasoning": decision.reasoning,
                "cascaded": cascaded,
                "latency_ms": round(latency_ms, 1),
                "signals": {
                    "task_type": signals.task_type.value,
                    "difficulty": signals.difficulty.value,
                    "context_size": signals.context_size,
                    "modality": signals.modality.value,
                    "failure_risk": signals.failure_risk,
                },
            },
        }

    def retrain(self, n_samples: int = 5_000) -> dict[str, Any]:
        """
        Retrain the Phase 4 learned router on recent request logs.
        Returns a summary of the training run.
        """
        logs = self._pipeline.fetch_recent(n=n_samples)
        router = self._get_learned_router()
        router.fit(logs)
        return {
            "samples_used": len(logs),
            "predictor_trained": router._predictor._trained,
        }

    def stats(self) -> list[dict]:
        """Return per-model aggregate statistics from the logging pipeline."""
        return self._pipeline.model_stats()

    # ── Internal routing dispatch ─────────────────────────────────────────────

    def _decide(
        self,
        phase: RoutingPhase,
        signals: Any,
        messages_raw: list[dict[str, Any]],
    ) -> RoutingDecision:
        if phase == RoutingPhase.RULES:
            return self._rules_router.route(signals)

        if phase == RoutingPhase.SEMANTIC:
            router = self._get_semantic_router()
            query = " ".join(
                m.get("content", "") if isinstance(m.get("content"), str) else ""
                for m in messages_raw[-2:]  # last user turn(s)
            )
            return router.route(signals, query)

        if phase in (RoutingPhase.CASCADE, RoutingPhase.LEARNED):
            # Get routing decision from learned or rules, then cascade handles execution
            if phase == RoutingPhase.LEARNED:
                return self._get_learned_router().route(signals)
            return self._rules_router.route(signals)

        return self._rules_router.route(signals)

    # ── Lazy router accessors ─────────────────────────────────────────────────

    def _get_semantic_router(self) -> SemanticRouter:
        if self._semantic_router is None:
            self._semantic_router = SemanticRouter(
                fallback_router=self._rules_router,
            )
        return self._semantic_router

    def _get_learned_router(self) -> LearnedRouter:
        if self._learned_router is None:
            self._learned_router = LearnedRouter(
                alpha=self._alpha,
                lambda_=self._lambda,
                beta=self._beta,
                fallback_router=self._rules_router,
            )
        return self._learned_router
