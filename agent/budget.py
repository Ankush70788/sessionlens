"""Shared limits for a team of agents.

With one agent, a step budget is enough. With several agents on the same free-tier key, three
things change: they share one requests-per-minute quota, they share one requests-per-day quota,
and one agent's runaway loop can starve the others. So the limits live here, outside any one
agent, and every model a team uses is wrapped in GovernedModel.

  RateLimiter  - at most `rpm` calls in any 60 s window (sleeps until a slot frees up)
  Budget       - total model calls and tokens for the whole team; past it, calls fail
  GovernedModel - a Model that asks both before each call and reports usage after
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from typing import Callable

from .llm import Model, ModelError


class BudgetExceeded(ModelError):
    """The team ran out of model calls or tokens. The loop ends with stop_reason "budget"."""
    is_budget = True  # the loop checks this flag, so loop.py need not import this module


class RateLimiter:
    def __init__(self, rpm: int | None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.rpm = rpm
        self.clock, self.sleep = clock, sleep
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()
        self.waited = 0.0  # total seconds spent waiting, for the trace

    def acquire(self) -> float:
        """Block until a call is allowed. Returns how long it waited."""
        if not self.rpm:
            return 0.0
        waited = 0.0
        with self.lock:
            while True:
                now = self.clock()
                while self.calls and now - self.calls[0] >= 60.0:
                    self.calls.popleft()
                if len(self.calls) < self.rpm:
                    self.calls.append(now)
                    self.waited += waited
                    return waited
                pause = 60.0 - (now - self.calls[0]) + 0.05
                self.sleep(pause)
                waited += pause


class Budget:
    def __init__(self, max_calls: int | None = None, max_tokens: int | None = None):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.calls = 0
        self.tokens = 0
        self.by_agent: dict[str, dict] = {}
        self.lock = threading.Lock()

    def reserve(self) -> None:
        with self.lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"team budget spent: {self.calls}/{self.max_calls} model calls")
            if self.max_tokens is not None and self.tokens >= self.max_tokens:
                raise BudgetExceeded(f"team budget spent: {self.tokens}/{self.max_tokens} tokens")
            self.calls += 1

    def record(self, agent: str, usage: dict) -> None:
        n = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        with self.lock:
            self.tokens += n
            a = self.by_agent.setdefault(agent, {"calls": 0, "tokens": 0})
            a["calls"] += 1
            a["tokens"] += n

    def snapshot(self) -> dict:
        with self.lock:
            return {"calls": self.calls, "max_calls": self.max_calls, "tokens": self.tokens,
                    "max_tokens": self.max_tokens,
                    "by_agent": {k: dict(v) for k, v in self.by_agent.items()}}


class GovernedModel:
    """Wraps a model so every call goes through the team's budget and the provider's limiter.
    `agent` names who is calling, so the budget can say who spent what."""

    def __init__(self, inner: Model, budget: Budget, limiter: RateLimiter | None = None,
                 agent: str = "agent"):
        self.inner, self.budget, self.limiter, self.agent = inner, budget, limiter, agent
        self.model = getattr(inner, "model", None)  # so describe() still names the real model

    def for_agent(self, agent: str) -> "GovernedModel":
        """Same model, budget and limiter, billed to another agent."""
        return GovernedModel(self.inner, self.budget, self.limiter, agent)

    def complete(self, system, messages, tools):
        self.budget.reserve()
        if self.limiter is not None:
            self.limiter.acquire()
        resp = self.inner.complete(system, messages, tools)
        self.budget.record(self.agent, resp.usage)
        return resp


# Conservative requests-per-minute defaults, so a team stays under free-tier limits. Free-tier
# limits change often and differ by model: check your provider's page and override with
# GEMINI_RPM, GROQ_RPM, OPENROUTER_RPM (0 = no limit).
DEFAULT_RPM = {"gemini": 8, "groq": 25, "openrouter": 15, "ollama": 0, "openai": 0, "fake": 0}

_limiters: dict[str, RateLimiter] = {}
_limiters_lock = threading.Lock()


def limiter_for(provider: str) -> RateLimiter:
    """One limiter per provider per process: two agents on the same key share it."""
    with _limiters_lock:
        if provider not in _limiters:
            env = os.environ.get(f"{provider.upper()}_RPM")
            rpm = int(env) if env else DEFAULT_RPM.get(provider, 0)
            _limiters[provider] = RateLimiter(rpm or None)
        return _limiters[provider]
