"""Tests for Phase 4 Learned Router (learned.py)."""

import time
import uuid

import pytest

from llm_router.learned import (
    LearnedRouter,
    SuccessPredictor,
    compute_utility,
    _signals_to_features,
)
from llm_router.models import (
    DifficultyLevel,
    ModelTier,
    Modality,
    RequestLog,
    RoutingPhase,
    RoutingSignals,
    TaskType,
)


def make_signals(
    task_type: TaskType = TaskType.CHAT,
    context_size: int = 1_000,
    difficulty: DifficultyLevel = DifficultyLevel.EASY,
    failure_risk: float = 0.1,
    has_structured_output: bool = False,
    modality: Modality = Modality.TEXT,
) -> RoutingSignals:
    return RoutingSignals(
        task_type=task_type,
        context_size=context_size,
        modality=modality,
        difficulty=difficulty,
        requires_realtime=False,
        failure_risk=failure_risk,
        has_structured_output=has_structured_output,
    )


def make_log(
    task_type: TaskType = TaskType.CHAT,
    model: ModelTier = ModelTier.GEMMA_LOCAL,
    validator_valid: bool = True,
    failure_risk: float = 0.1,
    difficulty: DifficultyLevel = DifficultyLevel.EASY,
) -> RequestLog:
    return RequestLog(
        request_id=str(uuid.uuid4()),
        timestamp=time.time(),
        task_type=task_type,
        prompt_length=500,
        modality=Modality.TEXT,
        difficulty=difficulty,
        failure_risk=failure_risk,
        selected_model=model,
        phase_used=RoutingPhase.RULES,
        routing_confidence=0.85,
        latency_ms=320.0,
        output_length=200,
        validator_valid=validator_valid,
    )


# ── Feature extraction ────────────────────────────────────────────────────────

class TestSignalsToFeatures:
    def test_feature_vector_length(self):
        signals = make_signals()
        features = _signals_to_features(signals)
        assert features.shape == (16,)

    def test_feature_values_finite(self):
        import numpy as np

        for task in TaskType:
            signals = make_signals(task_type=task)
            features = _signals_to_features(signals)
            assert np.all(np.isfinite(features))

    def test_different_signals_produce_different_features(self):
        import numpy as np

        f_chat = _signals_to_features(make_signals(task_type=TaskType.CHAT))
        f_code = _signals_to_features(make_signals(task_type=TaskType.CODING))
        assert not np.array_equal(f_chat, f_code)


# ── Utility function ──────────────────────────────────────────────────────────

class TestComputeUtility:
    def test_high_success_high_utility(self):
        u_high = compute_utility(p_success=0.95, model=ModelTier.GEMMA_LOCAL)
        u_low  = compute_utility(p_success=0.30, model=ModelTier.GEMMA_LOCAL)
        assert u_high > u_low

    def test_local_model_cheaper_than_frontier(self):
        # Same P(success) → local should have higher utility due to zero cost
        u_local    = compute_utility(p_success=0.8, model=ModelTier.GEMMA_LOCAL)
        u_frontier = compute_utility(p_success=0.8, model=ModelTier.QWEN_FRONTIER)
        assert u_local > u_frontier

    def test_weights_sum_to_one(self):
        # With alpha=1.0, lambda=0, beta=0 utility equals P(success)
        p = 0.75
        u = compute_utility(p, ModelTier.GEMMA_LOCAL, alpha=1.0, lambda_=0.0, beta=0.0)
        assert abs(u - p) < 1e-6

    def test_utility_decreases_with_cost_weight(self):
        # Hold alpha and beta constant; raise lambda_ → utility must drop for
        # an expensive model (Qwen has non-zero normalised cost).
        u_low_lambda  = compute_utility(0.8, ModelTier.QWEN_FRONTIER, alpha=0.6, lambda_=0.1, beta=0.3)
        u_high_lambda = compute_utility(0.8, ModelTier.QWEN_FRONTIER, alpha=0.6, lambda_=0.4, beta=0.3)
        assert u_low_lambda > u_high_lambda


# ── SuccessPredictor ──────────────────────────────────────────────────────────

class TestSuccessPredictor:
    def test_untrained_returns_prior(self):
        predictor = SuccessPredictor()
        signals   = make_signals()
        p = predictor.predict_proba(signals, ModelTier.GEMMA_LOCAL)
        assert p == 0.5  # uniform prior

    def test_insufficient_data_stays_untrained(self):
        predictor = SuccessPredictor()
        logs = [make_log() for _ in range(10)]  # below MIN_SAMPLES=50
        predictor.fit(logs)
        assert predictor._trained is False

    def test_training_with_enough_data(self):
        pytest.importorskip("sklearn")

        predictor = SuccessPredictor()
        # 60 successes on Gemma, 60 failures on Qwen → predictor should learn
        logs = (
            [make_log(model=ModelTier.GEMMA_LOCAL,   validator_valid=True)  for _ in range(30)]
            + [make_log(model=ModelTier.GEMMA_LOCAL, validator_valid=False) for _ in range(30)]
            + [make_log(model=ModelTier.QWEN_FRONTIER, validator_valid=True)  for _ in range(30)]
            + [make_log(model=ModelTier.QWEN_FRONTIER, validator_valid=False) for _ in range(30)]
        )
        predictor.fit(logs)
        assert predictor._trained is True

        # After training, predict_proba should return a float in [0, 1]
        signals = make_signals()
        p = predictor.predict_proba(signals, ModelTier.GEMMA_LOCAL)
        assert 0.0 <= p <= 1.0


# ── LearnedRouter ─────────────────────────────────────────────────────────────

class TestLearnedRouter:
    def test_untrained_falls_back_to_rules_phase(self):
        router   = LearnedRouter()
        signals  = make_signals(task_type=TaskType.CODING)
        decision = router.route(signals)
        # Phase label should be LEARNED even when falling back
        assert decision.phase == RoutingPhase.LEARNED

    def test_coding_fallback_selects_qwen(self):
        router   = LearnedRouter()
        signals  = make_signals(task_type=TaskType.CODING)
        decision = router.route(signals)
        # Rule-based fallback should pick Qwen for coding
        assert decision.selected_model == ModelTier.QWEN_FRONTIER

    def test_chat_fallback_selects_gemma(self):
        router   = LearnedRouter()
        signals  = make_signals(task_type=TaskType.CHAT)
        decision = router.route(signals)
        assert decision.selected_model == ModelTier.GEMMA_LOCAL

    def test_confidence_in_valid_range(self):
        router   = LearnedRouter()
        signals  = make_signals()
        decision = router.route(signals)
        assert 0.0 <= decision.confidence <= 1.0
