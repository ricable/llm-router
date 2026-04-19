"""
Worker Agent – Gemma 4 (local, efficient tier).

Workers handle atomic, well-scoped sub-tasks dispatched by the Supervisor.
Each WorkerAgent instance focuses on a single specialisation to exploit
Gemma 4's strength in repetitive, lower-complexity operations.

Specialisations (from PRD agentic framework):
  • text_extraction   – pull structured data from documents
  • summarisation     – distil long context into key points
  • code_snippet      – write or format small code blocks
  • search_synthesis  – summarise search result snippets
  • formatting        – convert between data formats (Markdown, JSON, CSV)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import litellm

logger = logging.getLogger(__name__)

_SYSTEM_PROMPTS: dict[str, str] = {
    "text_extraction": (
        "You are a precise data extraction agent. "
        "Extract exactly what is requested in the specified format. "
        "Output only the extracted data, no commentary."
    ),
    "summarisation": (
        "You are an expert summariser. "
        "Produce a concise, accurate summary that preserves all key information. "
        "Use bullet points where appropriate."
    ),
    "code_snippet": (
        "You are a code generation assistant. "
        "Write clean, correct, well-commented code. "
        "Output the code in a fenced code block."
    ),
    "search_synthesis": (
        "You are a research assistant. "
        "Synthesise the provided search results into a coherent, factual response. "
        "Cite sources using [Source N] notation."
    ),
    "formatting": (
        "You are a data formatting agent. "
        "Transform the input into the requested output format precisely. "
        "Output only the transformed data."
    ),
    "default": (
        "You are an efficient task-execution assistant. "
        "Complete the given task accurately and concisely."
    ),
}


class WorkerAgent:
    """
    Stateless worker that executes a single atomic sub-task via Gemma 4.

    Parameters
    ----------
    model:
        LiteLLM model string for the local worker model.
    specialisation:
        One of the keys in _SYSTEM_PROMPTS.  Controls the system prompt.
    temperature:
        Generation temperature (lower = more deterministic for structured tasks).
    """

    def __init__(
        self,
        model: str = "vllm/google/gemma-4-31b-it",
        specialisation: str = "default",
        temperature: float = 0.3,
    ) -> None:
        self._model = model
        self._specialisation = specialisation
        self._temperature = temperature
        self._system_prompt = _SYSTEM_PROMPTS.get(specialisation, _SYSTEM_PROMPTS["default"])

    # ── Public API ────────────────────────────────────────────────────────────

    def execute(
        self,
        task: str,
        context: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> str:
        """
        Execute a single atomic task.

        Parameters
        ----------
        task:
            The task instruction.
        context:
            Optional supporting context (document content, prior results, etc.).
        extra:
            Extra litellm.completion() keyword arguments (e.g. max_tokens).

        Returns
        -------
        The model's text response.
        """
        user_content = task
        if context:
            user_content = f"<context>\n{context}\n</context>\n\nTask: {task}"

        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": user_content},
        ]

        call_kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "timeout": 90,
        }
        if extra:
            call_kwargs.update(extra)

        try:
            response = litellm.completion(**call_kwargs)
            return response.choices[0].message.content or ""
        except Exception as exc:
            logger.error(
                "WorkerAgent(%s) failed for task '%s': %s",
                self._specialisation,
                task[:60],
                exc,
            )
            raise

    def batch_execute(self, tasks: list[str], context: Optional[str] = None) -> list[str]:
        """
        Execute a list of independent tasks sequentially.
        Returns results in the same order as the input tasks.
        """
        return [self.execute(task, context) for task in tasks]

    # ── Factory helpers ───────────────────────────────────────────────────────

    @classmethod
    def for_extraction(cls, model: str = "vllm/google/gemma-4-31b-it") -> "WorkerAgent":
        return cls(model=model, specialisation="text_extraction", temperature=0.1)

    @classmethod
    def for_summarisation(cls, model: str = "vllm/google/gemma-4-31b-it") -> "WorkerAgent":
        return cls(model=model, specialisation="summarisation", temperature=0.3)

    @classmethod
    def for_code(cls, model: str = "vllm/google/gemma-4-31b-it") -> "WorkerAgent":
        return cls(model=model, specialisation="code_snippet", temperature=0.2)

    @classmethod
    def for_formatting(cls, model: str = "vllm/google/gemma-4-31b-it") -> "WorkerAgent":
        return cls(model=model, specialisation="formatting", temperature=0.1)
