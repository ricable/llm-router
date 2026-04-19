"""
Supervisor Agent – Qwen 3.6 (frontier reasoning tier).

Responsibilities:
  1. Decompose complex user requests into a dependency-ordered list of
     atomic sub-tasks (the "plan").
  2. Dispatch each sub-task to the appropriate WorkerAgent.
  3. Verify the aggregated worker outputs before returning the final answer.

The Supervisor follows the "Thinker-Talker" CoT pattern: it emits a
<thinking> block with the decomposition plan, then a <tasks> JSON array
listing each atomic step.  WorkerAgent results are assembled in order and
a final verification pass is run.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import litellm

logger = logging.getLogger(__name__)

_DECOMPOSE_SYSTEM = """\
You are a task decomposition agent.  Given a complex user request, break it
down into a numbered list of atomic, independent sub-tasks.

Output ONLY a JSON array in this exact format (no prose outside the JSON):
[
  {"id": 1, "task": "<concise description>", "depends_on": []},
  {"id": 2, "task": "<concise description>", "depends_on": [1]},
  ...
]

Rules:
- Each task must be completable by a single LLM call.
- Express data dependencies via depends_on (list of prior task ids).
- Maximum 8 tasks.
"""

_VERIFY_SYSTEM = """\
You are a quality-review agent.  Given the original request and the
assembled worker outputs, produce a single, coherent, polished final answer.
Fix any inconsistencies, fill gaps, and ensure the response directly
satisfies the user's original intent.
"""


@dataclass
class SubTask:
    id: int
    task: str
    depends_on: list[int] = field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None


class SupervisorAgent:
    """
    Orchestrates a multi-step agentic workflow using the Supervisor-Worker pattern.

    Parameters
    ----------
    supervisor_model:
        LiteLLM model string for planning and verification (Qwen 3.6).
    worker_model:
        LiteLLM model string for sub-task execution (Gemma 4).
    max_workers:
        Maximum concurrent sub-task workers (sequential for simplicity here).
    """

    def __init__(
        self,
        supervisor_model: str = "openrouter/qwen/qwen3.6-plus-preview",
        worker_model: str = "vllm/google/gemma-4-31b-it",
        max_workers: int = 4,
    ) -> None:
        self._supervisor_model = supervisor_model
        self._worker_model = worker_model
        self._max_workers = max_workers

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, user_request: str, context: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """
        Execute the full Supervisor-Worker-Verifier pipeline.

        Returns
        -------
        dict with keys:
          final_answer   – polished final response
          plan           – list of SubTask decompositions
          worker_results – dict {task_id: result}
          steps          – total number of model calls made
        """
        logger.info("SupervisorAgent: decomposing request …")
        plan = self._decompose(user_request)

        if not plan:
            # Fallback: treat as a single task
            plan = [SubTask(id=1, task=user_request, depends_on=[])]

        logger.info("SupervisorAgent: %d sub-tasks planned.", len(plan))

        # Execute sub-tasks respecting dependency order
        results: dict[int, str] = {}
        steps = 1  # decomposition call
        for subtask in self._topological_order(plan):
            dep_context = self._gather_dependencies(subtask, results)
            result = self._execute_subtask(subtask.task, dep_context, context)
            results[subtask.id] = result
            subtask.result = result
            steps += 1

        # Verification pass (Qwen 3.6)
        final_answer = self._verify(user_request, plan, results)
        steps += 1

        return {
            "final_answer": final_answer,
            "plan": plan,
            "worker_results": results,
            "steps": steps,
        }

    # ── Decomposition ─────────────────────────────────────────────────────────

    def _decompose(self, user_request: str) -> list[SubTask]:
        """Call the supervisor model to decompose the request into sub-tasks."""
        messages = [
            {"role": "system", "content": _DECOMPOSE_SYSTEM},
            {"role": "user", "content": user_request},
        ]
        try:
            response = litellm.completion(
                model=self._supervisor_model,
                messages=messages,
                timeout=60,
            )
            raw = response.choices[0].message.content or ""
            return self._parse_plan(raw)
        except Exception as exc:
            logger.error("Decomposition failed: %s", exc)
            return []

    @staticmethod
    def _parse_plan(raw: str) -> list[SubTask]:
        """Extract and parse the JSON task array from the supervisor output."""
        # Strip any <thinking> block
        raw = re.sub(r"<thinking>.*?</thinking>", "", raw, flags=re.DOTALL).strip()
        # Find first JSON array
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []
        try:
            items = json.loads(match.group(0))
            return [
                SubTask(
                    id=item["id"],
                    task=item["task"],
                    depends_on=item.get("depends_on", []),
                )
                for item in items
            ]
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Failed to parse plan JSON: %s", exc)
            return []

    # ── Sub-task execution ────────────────────────────────────────────────────

    def _execute_subtask(
        self,
        task: str,
        dep_context: str,
        extra_context: Optional[dict[str, Any]],
    ) -> str:
        """Dispatch a single sub-task to the worker model (Gemma 4)."""
        system_content = "You are an efficient assistant completing a single focused task."
        user_content = task
        if dep_context:
            user_content = (
                f"<previous_results>\n{dep_context}\n</previous_results>\n\n"
                f"Task: {task}"
            )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
        try:
            response = litellm.completion(
                model=self._worker_model,
                messages=messages,
                timeout=120,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            logger.error("Worker failed for task '%s': %s", task[:60], exc)
            return f"[Worker error: {exc}]"

    # ── Verification ──────────────────────────────────────────────────────────

    def _verify(
        self,
        user_request: str,
        plan: list[SubTask],
        results: dict[int, str],
    ) -> str:
        """Run a final verification pass (Qwen 3.6) over assembled worker outputs."""
        assembled = "\n\n".join(
            f"### Sub-task {t.id}: {t.task}\n{results.get(t.id, '[no result]')}"
            for t in plan
        )
        messages = [
            {"role": "system", "content": _VERIFY_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Original request:\n{user_request}\n\n"
                    f"Worker outputs:\n{assembled}\n\n"
                    "Please produce the final, polished answer."
                ),
            },
        ]
        try:
            response = litellm.completion(
                model=self._supervisor_model,
                messages=messages,
                timeout=120,
            )
            return response.choices[0].message.content or assembled
        except Exception as exc:
            logger.error("Verification failed: %s", exc)
            return assembled

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _topological_order(plan: list[SubTask]) -> list[SubTask]:
        """
        Return sub-tasks in dependency-resolved order using Kahn's algorithm.
        Falls back to original order on cycle detection.
        """
        index = {t.id: t for t in plan}
        in_degree = {t.id: 0 for t in plan}
        for t in plan:
            for dep in t.depends_on:
                in_degree[t.id] = in_degree.get(t.id, 0) + 1

        queue = [t for t in plan if in_degree[t.id] == 0]
        ordered: list[SubTask] = []
        visited: set[int] = set()

        while queue:
            task = queue.pop(0)
            ordered.append(task)
            visited.add(task.id)
            # Unlock dependent tasks
            for t in plan:
                if task.id in t.depends_on and all(d in visited for d in t.depends_on):
                    queue.append(t)

        # Append any remaining (cycle or orphan)
        for t in plan:
            if t.id not in visited:
                ordered.append(t)

        return ordered

    @staticmethod
    def _gather_dependencies(subtask: SubTask, results: dict[int, str]) -> str:
        if not subtask.depends_on:
            return ""
        parts = [f"Task {dep}: {results[dep]}" for dep in subtask.depends_on if dep in results]
        return "\n\n".join(parts)
