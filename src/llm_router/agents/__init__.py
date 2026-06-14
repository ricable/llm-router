"""
Supervisor-Worker agentic subsystem.

Implements the "Economics of Token Gravity" paradigm from the PRD:
  • Supervisor (Qwen 3.6) – expensive reasoning for high-level planning
  • Workers    (Gemma 4)  – efficient local execution of atomic sub-tasks
  • Verifier   (Qwen 3.6) – final quality review before returning to user
"""

from .supervisor import SupervisorAgent
from .worker import WorkerAgent

__all__ = ["SupervisorAgent", "WorkerAgent"]
