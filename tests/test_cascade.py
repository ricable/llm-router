"""Tests for Phase 3 cascade routing and validators."""

import pytest

from llm_router.validators import (
    AgentPlanValidator,
    CitationGroundingValidator,
    JsonSchemaValidator,
    PythonSyntaxValidator,
    get_validator,
    validate_output,
)
from llm_router.models import TaskType


# ── PythonSyntaxValidator ─────────────────────────────────────────────────────

class TestPythonSyntaxValidator:
    def setup_method(self):
        self.v = PythonSyntaxValidator()

    def test_valid_function(self):
        code = "def add(a, b):\n    return a + b"
        result = self.v.validate(code)
        assert result.valid is True
        assert result.confidence > 0.5

    def test_fenced_code_block(self):
        code = "```python\ndef hello():\n    print('world')\n```"
        result = self.v.validate(code)
        assert result.valid is True

    def test_syntax_error(self):
        code = "def bad_func(\n    return 42"
        result = self.v.validate(code)
        assert result.valid is False
        assert result.error is not None
        assert "SyntaxError" in result.error

    def test_empty_output(self):
        result = self.v.validate("")
        assert result.valid is False

    def test_class_definition(self):
        code = "class Foo:\n    def __init__(self):\n        self.x = 1"
        result = self.v.validate(code)
        assert result.valid is True


# ── JsonSchemaValidator ───────────────────────────────────────────────────────

class TestJsonSchemaValidator:
    def setup_method(self):
        self.v = JsonSchemaValidator()

    def test_valid_json_object(self):
        output = '{"name": "Alice", "age": 30}'
        result = self.v.validate(output)
        assert result.valid is True

    def test_valid_json_array(self):
        output = '[{"id": 1}, {"id": 2}]'
        result = self.v.validate(output)
        assert result.valid is True

    def test_fenced_json_block(self):
        output = "```json\n{\"key\": \"value\"}\n```"
        result = self.v.validate(output)
        assert result.valid is True

    def test_invalid_json(self):
        output = "This is not JSON at all."
        result = self.v.validate(output)
        assert result.valid is False

    def test_pydantic_schema_validation_pass(self):
        from pydantic import BaseModel

        class Item(BaseModel):
            name: str
            price: float

        output = '{"name": "Widget", "price": 9.99}'
        result = self.v.validate(output, context={"schema": Item})
        assert result.valid is True

    def test_pydantic_schema_validation_fail(self):
        from pydantic import BaseModel

        class Item(BaseModel):
            name: str
            price: float

        output = '{"name": "Widget"}'  # missing 'price'
        result = self.v.validate(output, context={"schema": Item})
        assert result.valid is False
        assert "Schema violation" in (result.error or "")


# ── CitationGroundingValidator ────────────────────────────────────────────────

class TestCitationGroundingValidator:
    def setup_method(self):
        self.v = CitationGroundingValidator()

    def test_explicit_citation_marker(self):
        output = "According to the document, the answer is 42."
        result = self.v.validate(output)
        assert result.valid is True

    def test_bracket_citation(self):
        output = "The study found significant results [1] supporting this claim."
        result = self.v.validate(output)
        assert result.valid is True

    def test_verbatim_phrase_from_source(self):
        source = "The quick brown fox jumps over the lazy dog in the meadow"
        output = "As mentioned, the quick brown fox jumps over the lazy dog in the meadow."
        result = self.v.validate(output, context={"source_text": source})
        assert result.valid is True

    def test_uncited_hallucination(self):
        output = "The answer is definitely 42 because I know it."
        result = self.v.validate(output, context={"source_text": "unrelated content here"})
        assert result.valid is False


# ── AgentPlanValidator ────────────────────────────────────────────────────────

class TestAgentPlanValidator:
    def setup_method(self):
        self.v = AgentPlanValidator()

    def test_valid_numbered_plan(self):
        output = "1. Gather requirements\n2. Design the schema\n3. Implement the API"
        result = self.v.validate(output)
        assert result.valid is True

    def test_valid_bulleted_plan(self):
        output = "• Step one: research\n• Step two: prototype\n• Step three: test"
        result = self.v.validate(output)
        assert result.valid is True

    def test_insufficient_steps(self):
        output = "1. Do everything at once."
        result = self.v.validate(output)
        assert result.valid is False
        assert "step" in (result.error or "").lower()

    def test_unknown_tool_call(self):
        output = (
            '1. Call the API\n'
            '2. Process result with {"tool": "unknown_tool", "args": {}}\n'
            '3. Return output'
        )
        result = self.v.validate(
            output,
            context={"allowed_tools": ["web_search", "calculator"]},
        )
        assert result.valid is False


# ── Registry and dispatch ─────────────────────────────────────────────────────

class TestValidatorRegistry:
    def test_coding_validator_registered(self):
        v = get_validator(TaskType.CODING)
        assert v is not None
        assert v.name == "python_syntax"

    def test_extraction_validator_registered(self):
        v = get_validator(TaskType.EXTRACTION)
        assert v is not None
        assert v.name == "json_schema"

    def test_rag_validator_registered(self):
        v = get_validator(TaskType.RAG)
        assert v is not None
        assert v.name == "citation_grounding"

    def test_chat_has_no_validator(self):
        v = get_validator(TaskType.CHAT)
        assert v is None

    def test_validate_output_passthrough_for_chat(self):
        result = validate_output("anything", TaskType.CHAT)
        assert result.valid is True
        assert result.validator_name == "passthrough"
