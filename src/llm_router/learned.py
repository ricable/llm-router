"""
Phase 4 – Learned Router with Utility Optimisation.

Implements the formal utility function from the PRD:

    U(t, q) = α · P(success | t, q)  −  λ · normalised_cost(t)
                                      −  β · normalised_latency(t)

Where:
  t   = candidate model tier
  q   = request (represented as a feature vector)
  α   = accuracy weight  (default 0.6)
  λ   = cost weight      (default 0.2)
  β   = latency weight   (default 0.2)

P(success | t, q) is predicted by a Matrix-Factorisation–inspired classifier
trained on the accumulated request logs produced by the logging pipeline.
When fewer than MIN_SAMPLES logs exist the router degrades gracefully to a
Phase 1 rule-based decision.

Training data schema mirrors RequestLog in models.py.  The feature vector
encodes:
  • task_type (one-hot, 6 dims)
  • difficulty (one-hot, 3 dims)
  • log10(context_size)
  • failure_risk
  • has_structured_output (binary)
  • modality (one-hot, 4 dims)
  → total: 16 features
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np

from .models import (
    DifficultyLevel,
    ModelTier,
    Modality,
    RequestLog,
    RoutingDecision,
    RoutingPhase,
    RoutingSignals,
    TaskType,
)
from .policy import RuleBasedRouter

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

MIN_SAMPLES = 50           # Minimum logs before the learned model is used
ESCALATION_THRESHOLD = 0.70  # Route to frontier if P(success) < this

_TASK_TYPE_IDX: dict[TaskType, int] = {t: i for i, t in enumerate(TaskType)}
_DIFFICULTY_IDX: dict[DifficultyLevel, int] = {d: i for i, d in enumerate(DifficultyLevel)}
_MODALITY_IDX: dict[Modality, int] = {m: i for i, m in enumerate(Modality)}

# Per-model economic priors (USD / 1M tokens blended)
_MODEL_COST: dict[ModelTier, float] = {
    ModelTier.GEMMA_LOCAL: 0.0,
    ModelTier.GEMMA_LOCAL_VISION: 0.0,
    ModelTier.QWEN_FRONTIER: 8.0,
    ModelTier.CLAUDE_FALLBACK: 15.0,
}

# Per-model expected TTFT priors (ms)
_MODEL_LATENCY_MS: dict[ModelTier, float] = {
    ModelTier.GEMMA_LOCAL: 300.0,
    ModelTier.GEMMA_LOCAL_VISION: 350.0,
    ModelTier.QWEN_FRONTIER: 800.0,
    ModelTier.CLAUDE_FALLBACK: 600.0,
}


# ── Feature engineering ───────────────────────────────────────────────────────

def _signals_to_features(signals: RoutingSignals) -> np.ndarray:
    """
    Convert RoutingSignals into a fixed-length float32 feature vector.
    Shape: (16,)
    """
    # One-hot: task_type (6)
    task_oh = np.zeros(len(TaskType), dtype=np.float32)
    task_oh[_TASK_TYPE_IDX[signals.task_type]] = 1.0

    # One-hot: difficulty (3)
    diff_oh = np.zeros(len(DifficultyLevel), dtype=np.float32)
    diff_oh[_DIFFICULTY_IDX[signals.difficulty]] = 1.0

    # Continuous
    log_ctx = math.log10(max(1, signals.context_size))

    # One-hot: modality (4)
    mod_oh = np.zeros(len(Modality), dtype=np.float32)
    mod_oh[_MODALITY_IDX[signals.modality]] = 1.0

    return np.concatenate([
        task_oh,                                   # 6
        diff_oh,                                   # 3
        [log_ctx],                                 # 1
        [signals.failure_risk],                    # 1
        [float(signals.has_structured_output)],    # 1
        mod_oh,                                    # 4
    ])                                             # = 16


# ── Matrix-factorisation success predictor ────────────────────────────────────

class SuccessPredictor:
    """
    Lightweight logistic-regression model trained per model tier.

    Learns P(validator_valid=True | features, model_tier) from historical logs.
    Uses sklearn LogisticRegression as the inner estimator.
    Falls back to a uniform 0.5 probability when the model is untrained.
    """

    def __init__(self) -> None:
        self._models: dict[ModelTier, object] = {}
        self._trained = False

    def fit(self, logs: list[RequestLog]) -> None:
        """Train one logistic-regression classifier per model tier."""
        try:
            from sklearn.linear_model import LogisticRegression  # type: ignore
            from sklearn.preprocessing import StandardScaler  # type: ignore
        except ImportError:
            logger.warning("scikit-learn not installed; learned router will use priors only.")
            return

        if len(logs) < MIN_SAMPLES:
            logger.info(
                "Only %d samples available (need %d); skipping training.",
                len(logs),
                MIN_SAMPLES,
            )
            return

        # Group logs by model tier
        tier_logs: dict[ModelTier, list[RequestLog]] = {}
        for log in logs:
            tier_logs.setdefault(log.selected_model, []).append(log)

        for tier, tier_data in tier_logs.items():
            X = np.array([
                _signals_to_features(
                    RoutingSignals(
                        task_type=log.task_type,
                        context_size=log.prompt_length,
                        modality=log.modality,
                        difficulty=log.difficulty,
                        requires_realtime=False,
                        failure_risk=log.failure_risk,
                        has_structured_output=False,
                    )
                )
                for log in tier_data
            ])
            y = np.array([
                1 if log.validator_valid else 0
                for log in tier_data
            ])

            if y.sum() == 0 or y.sum() == len(y):
                # All same class – store a constant predictor
                self._models[tier] = float(y.mean())
                continue

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            clf = LogisticRegression(max_iter=200, random_state=42)
            clf.fit(X_scaled, y)
            self._models[tier] = (scaler, clf)

        self._trained = len(self._models) > 0
        logger.info("SuccessPredictor trained on %d logs.", len(logs))

    def predict_proba(
        self,
        signals: RoutingSignals,
        model_tier: ModelTier,
    ) -> float:
        """Return P(success) ∈ [0, 1] for the given (signals, tier) pair."""
        stored = self._models.get(model_tier)
        if stored is None:
            return 0.5  # Uninformed prior

        if isinstance(stored, float):
            return stored  # Constant predictor (all-same class)

        scaler, clf = stored
        X = _signals_to_features(signals).reshape(1, -1)
        X_scaled = scaler.transform(X)
        return float(clf.predict_proba(X_scaled)[0, 1])


# ── Utility function ──────────────────────────────────────────────────────────

def compute_utility(
    p_success: float,
    model: ModelTier,
    alpha: float = 0.6,
    lambda_: float = 0.2,
    beta: float = 0.2,
) -> float:
    """
    U(t, q) = α · P(success)  −  λ · norm_cost  −  β · norm_latency

    Costs and latencies are normalised to [0, 1] relative to the most
    expensive / slowest model in the pool.
    """
    max_cost    = max(_MODEL_COST.values()) or 1.0
    max_latency = max(_MODEL_LATENCY_MS.values()) or 1.0

    norm_cost    = _MODEL_COST[model]    / max_cost
    norm_latency = _MODEL_LATENCY_MS[model] / max_latency

    return alpha * p_success - lambda_ * norm_cost - beta * norm_latency


# ── Learned router ────────────────────────────────────────────────────────────

class LearnedRouter:
    """
    Phase 4 routing layer.

    Selects the model tier that maximises U(t, q) subject to the constraint
    that the winner must have P(success) ≥ ESCALATION_THRESHOLD.
    Falls back to Phase 1 when the predictor is untrained.
    """

    _CANDIDATE_TIERS = [
        ModelTier.GEMMA_LOCAL,
        ModelTier.QWEN_FRONTIER,
        ModelTier.CLAUDE_FALLBACK,
    ]

    def __init__(
        self,
        predictor: Optional[SuccessPredictor] = None,
        alpha: float = 0.6,
        lambda_: float = 0.2,
        beta: float = 0.2,
        escalation_threshold: float = ESCALATION_THRESHOLD,
        fallback_router: Optional[RuleBasedRouter] = None,
    ) -> None:
        self._predictor = predictor or SuccessPredictor()
        self._alpha = alpha
        self._lambda = lambda_
        self._beta = beta
        self._threshold = escalation_threshold
        self._fallback = fallback_router or RuleBasedRouter()

    # ── Public API ────────────────────────────────────────────────────────────

    def route(self, signals: RoutingSignals) -> RoutingDecision:
        """Select the utility-maximising model for the given signals."""
        if not self._predictor._trained:
            logger.debug("LearnedRouter: predictor untrained; falling back to rules.")
            decision = self._fallback.route(signals)
            return decision.model_copy(update={"phase": RoutingPhase.LEARNED})

        scores: dict[ModelTier, tuple[float, float]] = {}  # tier → (utility, p_success)
        for tier in self._CANDIDATE_TIERS:
            p = self._predictor.predict_proba(signals, tier)
            u = compute_utility(p, tier, self._alpha, self._lambda, self._beta)
            scores[tier] = (u, p)

        # Pick highest utility among tiers above the escalation threshold
        eligible = {t: (u, p) for t, (u, p) in scores.items() if p >= self._threshold}

        if eligible:
            best_tier = max(eligible, key=lambda t: eligible[t][0])
        else:
            # All models below threshold → pick the one with highest P(success)
            best_tier = max(scores, key=lambda t: scores[t][1])

        best_u, best_p = scores[best_tier]
        fallback = self._fallback._get_fallback(best_tier)

        score_lines = "; ".join(
            f"{t.value}: U={u:.3f} P(ok)={p:.2f}" for t, (u, p) in scores.items()
        )
        return RoutingDecision(
            selected_model=best_tier,
            reasoning=(
                f"Utility maximisation over {len(scores)} tiers – {score_lines}. "
                f"Winner: {best_tier.value} (U={best_u:.3f}, P(success)={best_p:.2f})."
            ),
            phase=RoutingPhase.LEARNED,
            confidence=round(best_p, 4),
            fallback_model=fallback,
            signals=signals,
        )

    def fit(self, logs: list[RequestLog]) -> None:
        """Delegate training to the underlying success predictor."""
        self._predictor.fit(logs)
