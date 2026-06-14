"""
Core data models shared across all routing phases.
"""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Optional, Union

from pydantic import BaseModel, Field


# ── Enumerations ──────────────────────────────────────────────────────────────

class TaskType(str, Enum):
    CHAT = "chat"
    CODING = "coding"
    RAG = "rag"
    EXTRACTION = "extraction"
    PLANNING = "planning"
    VISION = "vision"


class DifficultyLevel(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ModelTier(str, Enum):
    GEMMA_LOCAL = "gemma-local"
    GEMMA_LOCAL_VISION = "gemma-local-vision"
    QWEN_FRONTIER = "qwen-frontier"
    CLAUDE_FALLBACK = "claude-fallback"


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"


class RoutingPhase(str, Enum):
    RULES = "rules"
    SEMANTIC = "semantic"
    CASCADE = "cascade"
    LEARNED = "learned"


# ── Signal models ─────────────────────────────────────────────────────────────

class RoutingSignals(BaseModel):
    """All signals extracted from an incoming request by the pre-router (Stage A)."""

    task_type: TaskType
    context_size: int                  # Prompt length in tokens
    modality: Modality
    difficulty: DifficultyLevel
    requires_realtime: bool            # User needs fast TTFT (<500 ms)
    failure_risk: float                # 0.0–1.0; high risk → prefer frontier model
    has_structured_output: bool        # Request asks for JSON/schema output
    detected_keywords: list[str] = Field(default_factory=list)


# ── Routing decision ──────────────────────────────────────────────────────────

class RoutingDecision(BaseModel):
    """The routing decision emitted by the policy engine (Stage B)."""

    selected_model: ModelTier
    reasoning: str
    phase: RoutingPhase
    confidence: float = Field(ge=0.0, le=1.0)
    fallback_model: Optional[ModelTier] = None
    signals: RoutingSignals


# ── Validation models ─────────────────────────────────────────────────────────

class ValidationResult(BaseModel):
    valid: bool
    error: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    validator_name: str = "unknown"


# ── Request / response models (OpenAI-compatible) ─────────────────────────────

class ContentPart(BaseModel):
    """A single part of a multimodal message (text, image_url, etc.)."""

    type: str
    text: Optional[str] = None
    image_url: Optional[dict[str, str]] = None


class ChatMessage(BaseModel):
    role: str
    content: Union[str, list[ContentPart]]

    def as_text(self) -> str:
        """Return the text content regardless of modality format."""
        if isinstance(self.content, str):
            return self.content
        return " ".join(
            part.text for part in self.content if part.text is not None
        )


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request, extended with router hints."""

    model: str = "auto"
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = None
    stream: bool = False

    # ── Router-specific hints (all optional) ──────────────────────────────────
    router_phase: Optional[RoutingPhase] = None   # Force a specific phase
    latency_budget_ms: Optional[int] = None        # Hard latency constraint
    quality_threshold: Optional[float] = None      # Minimum quality score (0–1)

    def messages_as_dicts(self) -> list[dict[str, Any]]:
        """Convert messages to the dict format expected by LiteLLM."""
        result = []
        for msg in self.messages:
            if isinstance(msg.content, str):
                result.append({"role": msg.role, "content": msg.content})
            else:
                result.append({
                    "role": msg.role,
                    "content": [part.model_dump(exclude_none=True) for part in msg.content],
                })
        return result


# ── Request logging ───────────────────────────────────────────────────────────

class RequestLog(BaseModel):
    """Record persisted for every completed request (feeds Phase 4 training)."""

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = Field(default_factory=time.time)

    # Request metadata
    task_type: TaskType
    prompt_length: int             # Tokens
    modality: Modality
    difficulty: DifficultyLevel
    failure_risk: float

    # Routing outcome
    selected_model: ModelTier
    phase_used: RoutingPhase
    routing_confidence: float

    # Performance
    latency_ms: float
    output_length: int             # Tokens
    input_tokens: int = 0
    output_tokens: int = 0

    # Quality signals
    validator_valid: Optional[bool] = None
    cascaded: bool = False
    cascade_reason: Optional[str] = None
    user_rating: Optional[int] = None   # 1–5 stars
