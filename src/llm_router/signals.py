"""
Stage A – Signal Derivation and Pre-Routing.

Extracts RoutingSignals from incoming chat messages without calling any LLM.
Uses token counting, keyword sets, regex patterns, and modality detection.
"""

from __future__ import annotations

import re
from typing import Any

from .models import DifficultyLevel, Modality, RoutingSignals, TaskType

# ── Keyword lexicons ──────────────────────────────────────────────────────────

_CODING_KEYWORDS: frozenset[str] = frozenset({
    "debug", "refactor", "function", "class", "method", "variable",
    "algorithm", "code", "script", "program", "compile", "runtime",
    "syntax", "lint", "unit test", "integration test", "api",
    "database", "query", "sql", "json schema", "yaml", "dockerfile",
    "kubernetes", "deploy", "git", "commit", "branch", "merge",
    "regex", "parser", "library", "framework", "package", "import",
    "module", "repository", "codebase", "implement", "write a function",
    "write code", "create a class", "fix the bug", "fix this bug",
    "optimize this", "review this code", "add a test", "write tests",
    "stack trace", "traceback", "exception", "error message",
})

_PLANNING_KEYWORDS: frozenset[str] = frozenset({
    "step by step", "plan", "task list", "workflow", "pipeline",
    "agent", "multi-step", "orchestrate", "schedule", "roadmap",
    "phases", "milestones", "dependency", "breakdown",
})

_REASONING_KEYWORDS: frozenset[str] = frozenset({
    "compare", "analyze", "analyse", "evaluate", "trade-offs",
    "pros and cons", "recommend", "strategy", "design", "architecture",
    "architectural", "should i", "what is the best", "explain why",
    "deep dive", "comprehensive", "thorough analysis", "decision",
})

_EXTRACTION_KEYWORDS: frozenset[str] = frozenset({
    "extract", "parse", "format as", "convert to", "summarize",
    "list all", "find all", "output format", "structured output",
    "identify entities", "entity recognition", "table",
})

_RAG_KEYWORDS: frozenset[str] = frozenset({
    "based on", "according to", "from the document", "in the context",
    "given the following", "in the provided", "using the above",
    "from the text", "cite", "reference",
})

_REALTIME_KEYWORDS: frozenset[str] = frozenset({
    "quickly", "fast", "urgent", "immediate", "asap", "real-time",
    "as fast as possible", "concise", "brief", "short answer",
    "one line", "one sentence",
})

_HIGH_RISK_KEYWORDS: frozenset[str] = frozenset({
    "execute", "run in production", "deploy to production", "critical",
    "legal", "financial", "medical", "security", "authentication",
    "payment", "contract", "compliance", "regulatory", "hipaa", "gdpr",
})

_DIFFICULTY_HARD_PATTERNS: list[re.Pattern[str]] = [
    # Allow 0-3 adjective words between "design [a]" and the target noun
    re.compile(r"design\s+(?:a\s+)?(?:\w+\s+){0,3}(system|architecture|framework|platform)", re.I),
    re.compile(r"implement\s+(a\s+)?(complex|distributed|scalable|full)", re.I),
    re.compile(r"create\s+(a\s+)?(comprehensive|complete|end-to-end)", re.I),
    re.compile(r"refactor\s+(the\s+)?(entire|whole|complete)", re.I),
    re.compile(r"explain\s+(the\s+)?(inner workings|internals|mechanism)", re.I),
    re.compile(r"optimize\s+(for\s+)?(performance|scale|throughput)", re.I),
    re.compile(r"migrate\s+(the\s+)?(entire|whole|full)", re.I),
]

_DIFFICULTY_EASY_KEYWORDS: frozenset[str] = frozenset({
    "summarize", "rephrase", "translate", "what is", "define",
    "spell check", "grammar check", "rewrite briefly", "one sentence",
    "tldr", "briefly explain",
})

_STRUCTURED_OUTPUT_KEYWORDS: frozenset[str] = frozenset({
    "json", "yaml output", "structured", "format as", "output format",
    "return as", "schema", "pydantic", "dataclass",
})


# ── Token counting ────────────────────────────────────────────────────────────

def count_tokens(text: str) -> int:
    """Approximate token count without loading a full tokeniser."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Fallback: ~1 token per 4 characters (GPT-style BPE approximation)
        return max(1, len(text) // 4)


# ── Modality detection ────────────────────────────────────────────────────────

def detect_modality(messages: list[dict[str, Any]]) -> Modality:
    """Inspect message content parts for non-text modalities."""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type", "")
                if ptype == "image_url":
                    return Modality.IMAGE
                if ptype == "audio":
                    return Modality.AUDIO
                if ptype == "video":
                    return Modality.VIDEO
    return Modality.TEXT


# ── Task-type classification ──────────────────────────────────────────────────

def _keyword_score(text: str, keywords: frozenset[str]) -> int:
    """
    Count how many keywords appear in `text`.

    Single-word keywords use word-boundary matching to avoid false positives
    (e.g. "api" must not match inside "capital" or "rapidly").
    Multi-word phrases use plain substring matching.
    """
    count = 0
    for kw in keywords:
        if " " in kw:
            if kw in text:
                count += 1
        else:
            if re.search(r"\b" + re.escape(kw) + r"\b", text):
                count += 1
    return count


def detect_task_type(text_lower: str, modality: Modality) -> TaskType:
    """Classify the dominant task type from lowercased prompt text."""
    if modality != Modality.TEXT:
        return TaskType.VISION

    coding   = _keyword_score(text_lower, _CODING_KEYWORDS)
    planning = _keyword_score(text_lower, _PLANNING_KEYWORDS)
    rag      = _keyword_score(text_lower, _RAG_KEYWORDS)
    extract  = _keyword_score(text_lower, _EXTRACTION_KEYWORDS)

    # Bias: planning needs a lower bar to avoid being swallowed by coding
    planning_adj = planning * 2

    scores = {
        TaskType.CODING:     coding,
        TaskType.PLANNING:   planning_adj,
        TaskType.RAG:        rag * 2,
        TaskType.EXTRACTION: extract,
    }
    best_type, best_score = max(scores.items(), key=lambda x: x[1])
    return best_type if best_score > 0 else TaskType.CHAT


# ── Difficulty estimation ─────────────────────────────────────────────────────

def estimate_difficulty(text: str, text_lower: str, context_size: int) -> DifficultyLevel:
    """Return difficulty level based on patterns, keywords, and context size."""
    # Hard pattern match takes priority
    for pattern in _DIFFICULTY_HARD_PATTERNS:
        if pattern.search(text):
            return DifficultyLevel.HARD

    # Size-based escalation
    if context_size > 64_000:
        return DifficultyLevel.HARD
    if context_size > 8_000:
        return DifficultyLevel.MEDIUM

    # Keyword signals
    hard_kws = {"architectural", "comprehensive", "entire", "full system", "distributed"}
    if sum(1 for k in hard_kws if k in text_lower) >= 2:
        return DifficultyLevel.HARD

    if any(kw in text_lower for kw in _DIFFICULTY_EASY_KEYWORDS):
        return DifficultyLevel.EASY

    return DifficultyLevel.MEDIUM


# ── Failure-risk estimation ───────────────────────────────────────────────────

def compute_failure_risk(text_lower: str, task_type: TaskType) -> float:
    """
    Estimate the cost of a wrong answer on a 0.0–1.0 scale.
    Higher risk → prefer the frontier model.
    """
    risk = 0.0

    # Coding and planning outputs have external validators (tests, schemas)
    if task_type in (TaskType.CODING, TaskType.PLANNING):
        risk += 0.25

    # High-stakes domain keywords
    high_risk_hits = _keyword_score(text_lower, _HIGH_RISK_KEYWORDS)
    risk += min(0.4, high_risk_hits * 0.1)

    # Structured output requirements are binary pass/fail
    if _keyword_score(text_lower, _STRUCTURED_OUTPUT_KEYWORDS) > 0:
        risk += 0.2

    return round(min(1.0, risk), 3)


# ── Main entry point ──────────────────────────────────────────────────────────

def extract_signals(messages: list[dict[str, Any]]) -> RoutingSignals:
    """
    Derive all routing signals from a list of OpenAI-format message dicts.
    This is the sole public API of this module.
    """
    # Flatten all text content from the conversation
    text_parts: list[str] = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
    full_text = " ".join(text_parts)
    text_lower = full_text.lower()

    modality     = detect_modality(messages)
    context_size = count_tokens(full_text)
    task_type    = detect_task_type(text_lower, modality)
    difficulty   = estimate_difficulty(full_text, text_lower, context_size)
    failure_risk = compute_failure_risk(text_lower, task_type)

    # Collect matched keywords for explainability (capped at 20)
    all_keywords = (
        _CODING_KEYWORDS | _PLANNING_KEYWORDS | _REASONING_KEYWORDS
        | _EXTRACTION_KEYWORDS | _RAG_KEYWORDS
    )
    detected = [kw for kw in all_keywords if kw in text_lower][:20]

    return RoutingSignals(
        task_type=task_type,
        context_size=context_size,
        modality=modality,
        difficulty=difficulty,
        requires_realtime=_keyword_score(text_lower, _REALTIME_KEYWORDS) > 0,
        failure_risk=failure_risk,
        has_structured_output=_keyword_score(text_lower, _STRUCTURED_OUTPUT_KEYWORDS) > 0,
        detected_keywords=detected,
    )
