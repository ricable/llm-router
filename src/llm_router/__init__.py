"""
llm-router: Intelligent hybrid router for orchestrating local and frontier LLMs.

Routing phases
--------------
Phase 1 – Rule-based   : deterministic token/modality/keyword rules  (policy.py)
Phase 2 – Semantic     : embedding-based intent classification        (semantic.py)
Phase 3 – Cascade      : sequential validation + self-healing         (cascade.py)
Phase 4 – Learned      : ML utility-score optimiser                   (learned.py)
"""

from .router import HybridRouter
from .models import (
    ChatCompletionRequest,
    RoutingDecision,
    RoutingSignals,
    ModelTier,
    TaskType,
)

__all__ = [
    "HybridRouter",
    "ChatCompletionRequest",
    "RoutingDecision",
    "RoutingSignals",
    "ModelTier",
    "TaskType",
]
