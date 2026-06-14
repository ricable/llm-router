"""Tests for Stage A signal extraction (signals.py)."""

import pytest

from llm_router.signals import (
    count_tokens,
    detect_modality,
    detect_task_type,
    estimate_difficulty,
    extract_signals,
)
from llm_router.models import DifficultyLevel, Modality, TaskType


# ── Token counting ────────────────────────────────────────────────────────────

class TestCountTokens:
    def test_empty_string(self):
        assert count_tokens("") >= 0

    def test_short_text(self):
        # "Hello world" ≈ 2 tokens
        n = count_tokens("Hello world")
        assert 1 <= n <= 5

    def test_long_text_scales(self):
        short = count_tokens("word " * 10)
        long  = count_tokens("word " * 100)
        assert long > short


# ── Modality detection ────────────────────────────────────────────────────────

class TestDetectModality:
    def test_plain_text(self):
        messages = [{"role": "user", "content": "Hello"}]
        assert detect_modality(messages) == Modality.TEXT

    def test_image_url(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ]
        assert detect_modality(messages) == Modality.IMAGE

    def test_audio(self):
        messages = [
            {"role": "user", "content": [{"type": "audio", "audio": "base64data"}]}
        ]
        assert detect_modality(messages) == Modality.AUDIO

    def test_string_content_is_text(self):
        messages = [{"role": "user", "content": "Tell me about JSON"}]
        assert detect_modality(messages) == Modality.TEXT


# ── Task type detection ───────────────────────────────────────────────────────

class TestDetectTaskType:
    def test_coding_keywords(self):
        text = "write a function to sort a list in python"
        result = detect_task_type(text.lower(), Modality.TEXT)
        assert result == TaskType.CODING

    def test_rag_keywords(self):
        text = "Based on the provided document, summarize the main arguments."
        result = detect_task_type(text.lower(), Modality.TEXT)
        assert result == TaskType.RAG

    def test_vision_modality_overrides(self):
        text = "describe what you see"
        result = detect_task_type(text.lower(), Modality.IMAGE)
        assert result == TaskType.VISION

    def test_planning_keywords(self):
        text = "create a step by step plan for deploying a microservices architecture"
        result = detect_task_type(text.lower(), Modality.TEXT)
        assert result == TaskType.PLANNING

    def test_default_chat(self):
        text = "what is the capital of France"
        result = detect_task_type(text.lower(), Modality.TEXT)
        assert result == TaskType.CHAT


# ── Difficulty estimation ─────────────────────────────────────────────────────

class TestEstimateDifficulty:
    def test_short_easy(self):
        text = "summarize this paragraph"
        result = estimate_difficulty(text, text.lower(), context_size=200)
        assert result == DifficultyLevel.EASY

    def test_large_context_is_hard(self):
        text = "what does this code do"
        result = estimate_difficulty(text, text.lower(), context_size=100_000)
        assert result == DifficultyLevel.HARD

    def test_medium_context(self):
        text = "explain the following code"
        result = estimate_difficulty(text, text.lower(), context_size=20_000)
        assert result == DifficultyLevel.MEDIUM

    def test_hard_pattern(self):
        text = "Design a distributed system architecture for a real-time analytics platform"
        result = estimate_difficulty(text, text.lower(), context_size=500)
        assert result == DifficultyLevel.HARD


# ── Full signal extraction ────────────────────────────────────────────────────

class TestExtractSignals:
    def test_basic_extraction(self):
        messages = [{"role": "user", "content": "Hello, how are you?"}]
        signals = extract_signals(messages)
        assert signals.task_type == TaskType.CHAT
        assert signals.modality == Modality.TEXT
        assert signals.context_size > 0
        assert 0.0 <= signals.failure_risk <= 1.0

    def test_coding_signals(self):
        messages = [{"role": "user", "content": "Write a Python function to reverse a string"}]
        signals = extract_signals(messages)
        assert signals.task_type == TaskType.CODING
        assert signals.failure_risk > 0

    def test_structured_output_flag(self):
        messages = [{"role": "user", "content": "Return a JSON schema with name and age fields"}]
        signals = extract_signals(messages)
        assert signals.has_structured_output is True

    def test_realtime_flag(self):
        messages = [{"role": "user", "content": "Quickly tell me what 2+2 is"}]
        signals = extract_signals(messages)
        assert signals.requires_realtime is True

    def test_multipart_messages(self):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "debug this code for me"},
        ]
        signals = extract_signals(messages)
        assert signals.task_type == TaskType.CODING
