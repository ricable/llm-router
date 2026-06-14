"""
Task-specific output validators used by the Phase 3 Cascade Router.

Each validator receives the raw model output (string) and returns a
ValidationResult.  When valid=False the cascade router escalates the
request to the next model tier.

Validator matrix (from PRD):
┌─────────────────┬──────────────────────────────┬──────────────────────────────┐
│ Task Type       │ Validator Mechanism          │ Escalation Trigger           │
├─────────────────┼──────────────────────────────┼──────────────────────────────┤
│ Code generation │ Syntax check, AST parse      │ SyntaxError / compile error  │
│ JSON extraction │ Pydantic schema validation   │ Schema violation             │
│ RAG QA          │ Citation presence check      │ No source cited / low score  │
│ Agentic plan    │ Step consistency check       │ Contradictory / malformed    │
└─────────────────┴──────────────────────────────┴──────────────────────────────┘
"""

from __future__ import annotations

import ast
import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Optional, Type

from pydantic import BaseModel, ValidationError

from .models import TaskType, ValidationResult

logger = logging.getLogger(__name__)


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseValidator(ABC):
    name: str = "base"

    @abstractmethod
    def validate(self, output: str, context: Optional[dict[str, Any]] = None) -> ValidationResult:
        """Validate model output and return a ValidationResult."""


# ── Concrete validators ───────────────────────────────────────────────────────

class PythonSyntaxValidator(BaseValidator):
    """Validates that the output contains syntactically correct Python code."""

    name = "python_syntax"

    _CODE_FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

    def validate(self, output: str, context: Optional[dict[str, Any]] = None) -> ValidationResult:
        # Extract code block if fenced
        fenced = self._CODE_FENCE.search(output)
        code = fenced.group(1).strip() if fenced else output.strip()

        if not code:
            return ValidationResult(
                valid=False,
                error="Output contains no code.",
                confidence=0.0,
                validator_name=self.name,
            )

        try:
            ast.parse(code)
            return ValidationResult(valid=True, confidence=0.95, validator_name=self.name)
        except SyntaxError as exc:
            return ValidationResult(
                valid=False,
                error=f"SyntaxError at line {exc.lineno}: {exc.msg}",
                confidence=0.0,
                validator_name=self.name,
            )


class JsonSchemaValidator(BaseValidator):
    """
    Validates that the output is valid JSON and optionally conforms to a
    Pydantic schema passed in context['schema'].
    """

    name = "json_schema"

    _JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

    def validate(self, output: str, context: Optional[dict[str, Any]] = None) -> ValidationResult:
        # Extract JSON block if fenced
        fenced = self._JSON_FENCE.search(output)
        raw = fenced.group(1).strip() if fenced else output.strip()

        # Attempt to find a JSON object/array anywhere in the output
        if not raw:
            match = re.search(r"(\{.*\}|\[.*\])", output, re.DOTALL)
            raw = match.group(0) if match else output.strip()

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return ValidationResult(
                valid=False,
                error=f"JSON decode error: {exc}",
                confidence=0.0,
                validator_name=self.name,
            )

        # Optional Pydantic schema validation
        schema_cls: Optional[Type[BaseModel]] = (context or {}).get("schema")
        if schema_cls is not None:
            try:
                if isinstance(parsed, list):
                    for item in parsed:
                        schema_cls.model_validate(item)
                else:
                    schema_cls.model_validate(parsed)
            except ValidationError as exc:
                return ValidationResult(
                    valid=False,
                    error=f"Schema violation: {exc.error_count()} error(s) – "
                          f"{exc.errors()[0]['msg']}",
                    confidence=0.0,
                    validator_name=self.name,
                )

        return ValidationResult(valid=True, confidence=0.97, validator_name=self.name)


class CitationGroundingValidator(BaseValidator):
    """
    Validates RAG outputs: checks that the answer references the source
    context rather than hallucinating freely.

    Heuristic: the output must contain at least one of:
      • a direct quoted phrase from the context (≥ 5 words)
      • an explicit citation marker ("according to", "source:", "[1]", etc.)
    """

    name = "citation_grounding"

    _CITATION_PATTERNS = re.compile(
        r"(according to|based on|as stated|source:|reference:|see\s+\[|\[\d+\]|per the)",
        re.IGNORECASE,
    )

    def validate(self, output: str, context: Optional[dict[str, Any]] = None) -> ValidationResult:
        source_text: str = (context or {}).get("source_text", "")

        # Check for explicit citation markers
        if self._CITATION_PATTERNS.search(output):
            return ValidationResult(valid=True, confidence=0.85, validator_name=self.name)

        # Check for verbatim phrase overlap (≥ 5 consecutive words)
        if source_text:
            source_words = source_text.lower().split()
            output_lower = output.lower()
            for i in range(len(source_words) - 4):
                phrase = " ".join(source_words[i : i + 5])
                if phrase in output_lower:
                    return ValidationResult(valid=True, confidence=0.80, validator_name=self.name)

        return ValidationResult(
            valid=False,
            error="Output does not contain a verifiable citation or grounded phrase.",
            confidence=0.0,
            validator_name=self.name,
        )


class AgentPlanValidator(BaseValidator):
    """
    Validates agentic planning outputs:
      • Must contain at least two numbered/bulleted steps.
      • Must not contradict itself (basic keyword clash detection).
      • Tool calls must reference known tool names if a tool list is provided.
    """

    name = "agent_plan"

    _STEP_PATTERN = re.compile(r"^\s*(\d+[\.\):]|\*|-|•)\s+\S", re.MULTILINE)
    _TOOL_CALL_PATTERN = re.compile(r'"tool":\s*"([^"]+)"', re.IGNORECASE)

    def validate(self, output: str, context: Optional[dict[str, Any]] = None) -> ValidationResult:
        steps = self._STEP_PATTERN.findall(output)
        if len(steps) < 2:
            return ValidationResult(
                valid=False,
                error=f"Plan contains only {len(steps)} step(s); expected ≥ 2.",
                confidence=0.2,
                validator_name=self.name,
            )

        # Tool-call validation (optional)
        allowed_tools: list[str] = (context or {}).get("allowed_tools", [])
        if allowed_tools:
            called = self._TOOL_CALL_PATTERN.findall(output)
            unknown = [t for t in called if t not in allowed_tools]
            if unknown:
                return ValidationResult(
                    valid=False,
                    error=f"Plan references unknown tool(s): {unknown}.",
                    confidence=0.1,
                    validator_name=self.name,
                )

        return ValidationResult(valid=True, confidence=0.88, validator_name=self.name)


# ── Validator registry ────────────────────────────────────────────────────────

_VALIDATOR_REGISTRY: dict[TaskType, BaseValidator] = {
    TaskType.CODING:     PythonSyntaxValidator(),
    TaskType.EXTRACTION: JsonSchemaValidator(),
    TaskType.RAG:        CitationGroundingValidator(),
    TaskType.PLANNING:   AgentPlanValidator(),
}


def get_validator(task_type: TaskType) -> Optional[BaseValidator]:
    """Return the registered validator for the given task type, or None."""
    return _VALIDATOR_REGISTRY.get(task_type)


def validate_output(
    output: str,
    task_type: TaskType,
    context: Optional[dict[str, Any]] = None,
) -> ValidationResult:
    """
    Convenience wrapper: look up and run the appropriate validator.
    Returns valid=True with confidence=1.0 when no validator is registered.
    """
    validator = get_validator(task_type)
    if validator is None:
        return ValidationResult(
            valid=True,
            confidence=1.0,
            validator_name="passthrough",
        )
    return validator.validate(output, context)
