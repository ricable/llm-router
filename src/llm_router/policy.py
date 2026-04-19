"""
Phase 1 – Rule-Based Router (Stage B: Policy Application).

Implements deterministic routing via token-count thresholds, modality
detection, keyword biases, and explicit fallback chains.  No ML involved.

Routing table (from PRD):
┌─────────────────────────────────┬──────────────────────┬─────────────────────────────┐
│ Request Pattern                 │ Initial Model        │ Escalation Strategy         │
├─────────────────────────────────┼──────────────────────┼─────────────────────────────┤
│ Short Chat, Rewriting, Summary  │ Gemma 4 (local)      │ Escalate if length > 4K     │
│ Image / Document Extraction     │ Gemma 4 (vision)     │ Escalate for complex reason │
│ Code Generation / Debugging     │ Qwen 3.6 (frontier)  │ Escalate for repo-scale     │
│ Planning and Tool-Using Agents  │ Qwen 3.6             │ Cascade with verify loops   │
│ High-Volume RAG QA              │ Gemma 4 (local)      │ Escalate for citation checks│
└─────────────────────────────────┴──────────────────────┴─────────────────────────────┘
"""

from __future__ import annotations

from .models import (
    DifficultyLevel,
    Modality,
    ModelTier,
    RoutingDecision,
    RoutingPhase,
    RoutingSignals,
    TaskType,
)


class RuleBasedRouter:
    """
    Phase 1 deterministic router.

    Decision priority (highest → lowest):
      1. Context window overflow   (> 64K tokens → must use Qwen)
      2. Non-text modality         (image/audio/video → Gemma vision)
      3. Latency budget            (realtime → Gemma regardless)
      4. Task type + difficulty    (coding/planning → Qwen; rest → Gemma)
      5. Structured-output risk    (high risk + schema → Qwen)
      6. Default                   (Gemma for everything else)
    """

    def __init__(
        self,
        token_threshold_standard: int = 8_000,
        token_threshold_long: int = 64_000,
    ) -> None:
        self.threshold_standard = token_threshold_standard
        self.threshold_long = token_threshold_long

    # ── Public API ────────────────────────────────────────────────────────────

    def route(self, signals: RoutingSignals) -> RoutingDecision:
        """Return a RoutingDecision for the given pre-computed signals."""
        model, reasoning, confidence = self._apply_rules(signals)

        # Always configure a fallback one tier up
        fallback = self._get_fallback(model)

        return RoutingDecision(
            selected_model=model,
            reasoning=reasoning,
            phase=RoutingPhase.RULES,
            confidence=confidence,
            fallback_model=fallback,
            signals=signals,
        )

    # ── Internal rule engine ─────────────────────────────────────────────────

    def _apply_rules(
        self, s: RoutingSignals
    ) -> tuple[ModelTier, str, float]:
        # Rule 1: Context overflow – Qwen 3.6 has 1M-token window
        if s.context_size > self.threshold_long:
            return (
                ModelTier.QWEN_FRONTIER,
                f"Context size {s.context_size:,} tokens exceeds standard "
                f"threshold ({self.threshold_long:,}); routing to Qwen 3.6 "
                "for its 1M-token context window.",
                0.97,
            )

        # Rule 2: Non-text modality – Gemma 4 has native vision/audio support
        if s.modality != Modality.TEXT:
            return (
                ModelTier.GEMMA_LOCAL_VISION,
                f"Request contains {s.modality.value} content; routing to "
                "Gemma 4 vision checkpoint for native multimodal inference.",
                0.95,
            )

        # Rule 3: Hard realtime constraint – prefer local low-latency model
        if s.requires_realtime and s.difficulty != DifficultyLevel.HARD:
            return (
                ModelTier.GEMMA_LOCAL,
                "Real-time latency budget detected; routing to Gemma 4 local "
                "for minimal TTFT (~300 ms).",
                0.88,
            )

        # Rule 4a: Coding tasks → Qwen 3.6 (specialised coding benchmark)
        if s.task_type == TaskType.CODING:
            if s.difficulty == DifficultyLevel.HARD or s.context_size > self.threshold_standard:
                return (
                    ModelTier.QWEN_FRONTIER,
                    "Hard or long-context coding task; routing to Qwen 3.6 "
                    "for superior code reasoning and 1M-token repository access.",
                    0.92,
                )
            return (
                ModelTier.QWEN_FRONTIER,
                "Coding task detected; routing to Qwen 3.6 for specialised "
                "software-engineering capabilities.",
                0.88,
            )

        # Rule 4b: Planning / agentic tasks → Qwen 3.6 (Thinker-Talker CoT)
        if s.task_type == TaskType.PLANNING:
            return (
                ModelTier.QWEN_FRONTIER,
                "Agentic planning task; routing to Qwen 3.6 for multi-step "
                "chain-of-thought via its Thinker-Talker architecture.",
                0.90,
            )

        # Rule 5: Structured-output with high failure risk → Qwen 3.6
        if s.has_structured_output and s.failure_risk >= 0.5:
            return (
                ModelTier.QWEN_FRONTIER,
                f"Structured output requested with failure risk "
                f"{s.failure_risk:.2f}; escalating to Qwen 3.6 for "
                "reliable schema adherence.",
                0.85,
            )

        # Rule 6a: RAG / extraction tasks (low risk) → efficient Gemma 4
        if s.task_type in (TaskType.RAG, TaskType.EXTRACTION):
            return (
                ModelTier.GEMMA_LOCAL,
                f"{s.task_type.value.capitalize()} task with standard context; "
                "routing to Gemma 4 for cost-efficient local inference.",
                0.87,
            )

        # Rule 6b: Default – chat / rewriting / summarisation → Gemma 4
        return (
            ModelTier.GEMMA_LOCAL,
            f"Low-complexity {s.task_type.value} task "
            f"({s.context_size:,} tokens); routing to Gemma 4 to minimise "
            "API cost and latency.",
            0.82,
        )

    @staticmethod
    def _get_fallback(model: ModelTier) -> ModelTier:
        """Return the next-tier model for automatic fallback."""
        _fallback_map: dict[ModelTier, ModelTier] = {
            ModelTier.GEMMA_LOCAL: ModelTier.QWEN_FRONTIER,
            ModelTier.GEMMA_LOCAL_VISION: ModelTier.QWEN_FRONTIER,
            ModelTier.QWEN_FRONTIER: ModelTier.CLAUDE_FALLBACK,
            ModelTier.CLAUDE_FALLBACK: ModelTier.CLAUDE_FALLBACK,
        }
        return _fallback_map[model]
