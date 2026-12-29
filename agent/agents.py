"""An agent, as data: a name, a system prompt, a model, tools and a step budget.

The loop in loop.py already runs any agent. What makes the coder, the researcher and the reward
agent different is only this spec. Keeping it as data means the orchestrator can start, count and
trace agents without knowing what each one does.
"""
from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Callable

from .llm import Model
from .loop import RunResult, run_agent
from .tools import Tool
from .trace import tagged

Listener = Callable[[str, dict], None]


@dataclass
class AgentSpec:
    name: str                      # the role: "coder", "researcher", "reward"
    system: str                    # its system prompt
    model: Model                   # may differ per agent (the judge must not be the worker's model)
    tools: list[Tool] = field(default_factory=list)
    max_steps: int = 30
    check_final: Callable[[str], str | None] | None = None  # a program's gate on the answer


_counts: dict[str, itertools.count] = {}
_counts_lock = threading.Lock()


def new_agent_id(role: str) -> str:
    """researcher#1, researcher#2, ...: one id per run, so two runs of a role stay apart."""
    with _counts_lock:
        return f"{role}#{next(_counts.setdefault(role, itertools.count(1)))}"


def run_spec(spec: AgentSpec, task: str, on_event: Listener | None = None,
             parent_id: str | None = None, agent_id: str | None = None,
             extra_tools: list[Tool] = (), history: list | None = None
             ) -> tuple[str, RunResult]:
    """Run one agent. Returns its agent_id (so children can name it as their parent) and result."""
    agent_id = agent_id or new_agent_id(spec.name)
    model = spec.model.for_agent(agent_id) if hasattr(spec.model, "for_agent") else spec.model
    result = run_agent(model, task, [*spec.tools, *extra_tools], system=spec.system,
                       max_steps=spec.max_steps,
                       on_event=tagged(on_event, agent_id, parent_id, spec.name),
                       check_final=spec.check_final, history=history)
    return agent_id, result
