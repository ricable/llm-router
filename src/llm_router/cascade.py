"""
Phase 3 – Cascading Validation and Self-Healing Router.

Implements the "Six Sigma" reliability cascade from the PRD:

  1. Route to the initial model (from Phase 1 or 2).
  2. Validate the output with the task-specific validator.
  3. If validation fails → escalate to the next-tier model, providing:
       • the original prompt
       • the failed output
       • the validation error message  (for self-correction context)
  4. Return the first valid response, or the best available after max retries.

Uses `litellm.completion()` so every backend (Ollama, vLLM, OpenRouter,
Anthropic, OpenAI) is accessed through a single unified interface.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import litellm

from .models import (
    ModelTier,
    RoutingDecision,
    RoutingPhase,
    RoutingSignals,
    TaskType,
    ValidationResult,
)
from .validators import validate_output

logger = logging.getLogger(__name__)

# Ordered escalation ladder: if a model fails, try the next one in the list.
_ESCALATION_LADDER: list[ModelTier] = [
    ModelTier.GEMMA_LOCAL,
    ModelTier.GEMMA_LOCAL_VISION,
    ModelTier.QWEN_FRONTIER,
    ModelTier.CLAUDE_FALLBACK,
]

# System prompt injected on escalation to guide self-correction
_SELF_HEAL_SYSTEM = (
    "You are a helpful assistant that corrects flawed outputs. "
    "The previous model attempted the task but produced an invalid response. "
    "Review the error and produce a corrected, valid answer."
)


class CascadeRouter:
    """
    Phase 3 routing layer.

    Wraps any upstream router (Phase 1 or 2) and adds validation +
    automatic escalation on failure.
    """

    def __init__(
        self,
        upstream_decision: Optional[RoutingDecision] = None,
        max_escalations: int = 2,
        validation_context: Optional[dict[str, Any]] = None,
    ) -> None:
        self._upstream = upstream_decision
        self._max_escalations = max_escalations
        self._validation_context = validation_context or {}

    # ── Public API ────────────────────────────────────────────────────────────

    def execute(
        self,
        messages: list[dict[str, Any]],
        signals: RoutingSignals,
        initial_decision: RoutingDecision,
        model_name_map: Optional[dict[ModelTier, str]] = None,
    ) -> dict[str, Any]:
        """
        Run the cascade execution loop.

        Parameters
        ----------
        messages:
            OpenAI-format message dicts to send to the model.
        signals:
            Pre-computed routing signals.
        initial_decision:
            The routing decision from Phase 1 or 2.
        model_name_map:
            Optional mapping from ModelTier enum to actual LiteLLM model string.

        Returns
        -------
        dict with keys:
          content          – final answer text
          model_used       – ModelTier that produced the accepted answer
          validation       – ValidationResult of the final answer
          cascaded         – bool, True if escalation occurred
          cascade_steps    – list of (ModelTier, ValidationResult) tuples
          latency_ms       – total wall-clock time in ms
        """
        name_map = model_name_map or self._default_name_map()
        t0 = time.perf_counter()

        current_model = initial_decision.selected_model
        current_messages = list(messages)
        cascade_steps: list[tuple[ModelTier, ValidationResult]] = []
        escalations = 0

        while True:
            model_str = name_map.get(current_model, current_model.value)
            logger.info("Cascade attempt: model=%s", model_str)

            response_text, usage = self._call_model(model_str, current_messages)

            result = validate_output(
                response_text,
                signals.task_type,
                self._validation_context,
            )
            cascade_steps.append((current_model, result))

            if result.valid:
                latency = (time.perf_counter() - t0) * 1000
                return {
                    "content": response_text,
                    "model_used": current_model,
                    "validation": result,
                    "cascaded": escalations > 0,
                    "cascade_steps": cascade_steps,
                    "latency_ms": latency,
                    "usage": usage,
                }

            logger.warning(
                "Validation failed (model=%s, validator=%s): %s",
                model_str,
                result.validator_name,
                result.error,
            )

            if escalations >= self._max_escalations:
                logger.error(
                    "Max escalations (%d) reached; returning best available output.",
                    self._max_escalations,
                )
                latency = (time.perf_counter() - t0) * 1000
                return {
                    "content": response_text,
                    "model_used": current_model,
                    "validation": result,
                    "cascaded": True,
                    "cascade_steps": cascade_steps,
                    "latency_ms": latency,
                    "usage": usage,
                }

            # Escalate: inject self-correction context
            next_model = self._next_in_ladder(current_model)
            current_messages = self._build_correction_messages(
                original_messages=messages,
                failed_output=response_text,
                error=result.error or "Unknown validation error",
            )
            current_model = next_model
            escalations += 1

    # ── Model invocation ──────────────────────────────────────────────────────

    @staticmethod
    def _call_model(
        model: str,
        messages: list[dict[str, Any]],
    ) -> tuple[str, dict[str, int]]:
        """Call a model via LiteLLM and return (text, usage_dict)."""
        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                timeout=120,
            )
            text = response.choices[0].message.content or ""
            usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            }
            return text, usage
        except Exception as exc:
            logger.error("Model call failed (model=%s): %s", model, exc)
            raise

    # ── Helper methods ────────────────────────────────────────────────────────

    @staticmethod
    def _next_in_ladder(current: ModelTier) -> ModelTier:
        """Return the next escalation tier above `current`."""
        try:
            idx = _ESCALATION_LADDER.index(current)
            return _ESCALATION_LADDER[min(idx + 1, len(_ESCALATION_LADDER) - 1)]
        except ValueError:
            return ModelTier.CLAUDE_FALLBACK

    @staticmethod
    def _build_correction_messages(
        original_messages: list[dict[str, Any]],
        failed_output: str,
        error: str,
    ) -> list[dict[str, Any]]:
        """
        Build a new message list that provides the failed output + error
        as context, prompting the next model to self-correct.
        """
        # Prepend a system message explaining the correction task
        correction_system = {
            "role": "system",
            "content": _SELF_HEAL_SYSTEM,
        }
        correction_context = {
            "role": "user",
            "content": (
                f"The previous model produced this response:\n\n"
                f"<previous_response>\n{failed_output}\n</previous_response>\n\n"
                f"It was rejected for the following reason:\n"
                f"<validation_error>\n{error}\n</validation_error>\n\n"
                "Please produce a corrected, valid response to the original request."
            ),
        }
        return [correction_system] + original_messages + [correction_context]

    @staticmethod
    def _default_name_map() -> dict[ModelTier, str]:
        return {
            ModelTier.GEMMA_LOCAL: "vllm/google/gemma-4-31b-it",
            ModelTier.GEMMA_LOCAL_VISION: "vllm/google/gemma-4-31b-it",
            ModelTier.QWEN_FRONTIER: "openrouter/qwen/qwen3.6-plus-preview",
            ModelTier.CLAUDE_FALLBACK: "anthropic/claude-sonnet-4-6",
        }
