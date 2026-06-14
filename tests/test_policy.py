"""Tests for Phase 1 Rule-Based Router (policy.py)."""

import pytest

from llm_router.policy import RuleBasedRouter
from llm_router.models import (
    DifficultyLevel,
    ModelTier,
    Modality,
    RoutingPhase,
    RoutingSignals,
    TaskType,
)


def make_signals(
    task_type: TaskType = TaskType.CHAT,
    context_size: int = 1_000,
    modality: Modality = Modality.TEXT,
    difficulty: DifficultyLevel = DifficultyLevel.EASY,
    requires_realtime: bool = False,
    failure_risk: float = 0.0,
    has_structured_output: bool = False,
) -> RoutingSignals:
    return RoutingSignals(
        task_type=task_type,
        context_size=context_size,
        modality=modality,
        difficulty=difficulty,
        requires_realtime=requires_realtime,
        failure_risk=failure_risk,
        has_structured_output=has_structured_output,
    )


class TestRuleBasedRouter:
    def setup_method(self):
        self.router = RuleBasedRouter(
            token_threshold_standard=8_000,
            token_threshold_long=64_000,
        )

    # ── Context overflow ──────────────────────────────────────────────────────

    def test_large_context_goes_to_qwen(self):
        signals = make_signals(context_size=100_000)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.QWEN_FRONTIER
        assert decision.phase == RoutingPhase.RULES

    def test_standard_context_eligible_for_gemma(self):
        signals = make_signals(context_size=4_000, task_type=TaskType.CHAT)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL

    # ── Modality ──────────────────────────────────────────────────────────────

    def test_image_routes_to_gemma_vision(self):
        signals = make_signals(modality=Modality.IMAGE)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL_VISION

    def test_audio_routes_to_gemma_vision(self):
        signals = make_signals(modality=Modality.AUDIO)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL_VISION

    # ── Realtime ──────────────────────────────────────────────────────────────

    def test_realtime_easy_goes_to_gemma(self):
        signals = make_signals(requires_realtime=True, difficulty=DifficultyLevel.EASY)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL

    def test_realtime_hard_coding_still_goes_to_qwen(self):
        signals = make_signals(
            task_type=TaskType.CODING,
            requires_realtime=True,
            difficulty=DifficultyLevel.HARD,
        )
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.QWEN_FRONTIER

    # ── Task type routing ─────────────────────────────────────────────────────

    def test_coding_routes_to_qwen(self):
        signals = make_signals(task_type=TaskType.CODING)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.QWEN_FRONTIER

    def test_planning_routes_to_qwen(self):
        signals = make_signals(task_type=TaskType.PLANNING)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.QWEN_FRONTIER

    def test_rag_routes_to_gemma(self):
        signals = make_signals(task_type=TaskType.RAG)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL

    def test_extraction_routes_to_gemma(self):
        signals = make_signals(task_type=TaskType.EXTRACTION)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL

    def test_chat_routes_to_gemma(self):
        signals = make_signals(task_type=TaskType.CHAT)
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL

    # ── Structured output risk ────────────────────────────────────────────────

    def test_high_risk_structured_output_escalates(self):
        signals = make_signals(
            task_type=TaskType.CHAT,
            has_structured_output=True,
            failure_risk=0.6,
        )
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.QWEN_FRONTIER

    def test_low_risk_structured_stays_on_gemma(self):
        signals = make_signals(
            task_type=TaskType.EXTRACTION,
            has_structured_output=True,
            failure_risk=0.2,
        )
        decision = self.router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL

    # ── Fallback chain ────────────────────────────────────────────────────────

    def test_fallback_for_gemma_is_qwen(self):
        signals = make_signals(task_type=TaskType.CHAT)
        decision = self.router.route(signals)
        assert decision.fallback_model == ModelTier.QWEN_FRONTIER

    def test_fallback_for_qwen_is_claude(self):
        signals = make_signals(task_type=TaskType.CODING)
        decision = self.router.route(signals)
        assert decision.fallback_model == ModelTier.CLAUDE_FALLBACK

    # ── Decision quality ──────────────────────────────────────────────────────

    def test_confidence_in_valid_range(self):
        for task in TaskType:
            signals = make_signals(task_type=task)
            decision = self.router.route(signals)
            assert 0.0 <= decision.confidence <= 1.0

    def test_reasoning_is_non_empty(self):
        signals = make_signals(task_type=TaskType.CODING)
        decision = self.router.route(signals)
        assert len(decision.reasoning) > 10
