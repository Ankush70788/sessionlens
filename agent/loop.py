"""The agent loop. This is the whole idea of an agent, and it is short:

    ask the model -> it answers with text, or asks for tools
    if no tools were asked for -> it is done
    else run each tool, append the results, and ask again

Everything else in a harness (budgets, error handling, tracing, context management, sandboxing)
is built around these few lines.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from .llm import Message, Model, ModelError, ToolCall
from .tools import Tool, ToolError

DEFAULT_SYSTEM = """You are a careful coding agent working inside one project folder.
Use the tools to inspect files before changing them. Paths are relative to the project root.
When the task is finished, reply with a short summary and no tool calls."""

TYPE_CHECKS = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
               "object": dict, "array": list}


@dataclass
class RunResult:
    stop_reason: str  # "done" | "max_steps" | "model_error" | "budget" | "quota"
    final_text: str
    steps: int
    messages: list[Message]
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    error: str | None = None


def check_args(tool: Tool, args: dict) -> str | None:
    """Catch bad arguments before running the tool, and say what is wrong in plain words.
    The model fixes its call far more reliably from a clear message than from a traceback."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    schema = tool.spec.parameters
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    props = schema.get("properties", {})
    unknown = [k for k in args if k not in props]
    if unknown:
        return f"unknown argument(s): {', '.join(unknown)}; allowed: {', '.join(props)}"
    for k, v in args.items():
        want = props[k].get("type")
        if want in TYPE_CHECKS and (not isinstance(v, TYPE_CHECKS[want]) or
                                    (want == "integer" and isinstance(v, bool))):
            return f"argument {k!r} must be of type {want}"
    return None


def execute(call: ToolCall, tools: dict[str, Tool]) -> Message:
    """Run one tool call. Every failure becomes a tool result the model can read; nothing here
    raises, because one bad call should cost one step, not the whole run."""
    def result(text: str, is_error: bool = False) -> Message:
        return Message("tool", text=text, tool_call_id=call.id, tool_name=call.name,
                       is_error=is_error)

    tool = tools.get(call.name)
    if tool is None:
        return result(f"unknown tool {call.name!r}; available: {', '.join(tools)}", True)
    problem = check_args(tool, call.args)
    if problem:
        return result(problem, True)
    try:
        return result(tool.fn(call.args))
    except ToolError as e:
        return result(str(e), True)
    except Exception as e:  # a bug in the tool itself: still report it, don't crash the run
        return result(f"tool crashed: {type(e).__name__}: {e}", True)


def describe(model: Model) -> str:
    name = getattr(model, "model", None)
    return f"{type(model).__name__}:{name}" if name else type(model).__name__


def run_agent(model: Model, task: str, tools: list[Tool], system: str = DEFAULT_SYSTEM,
              max_steps: int = 30, on_event: Callable[[str, dict], None] | None = None,
              check_final: Callable[[str], str | None] | None = None,
              max_final_checks: int = 2, history: list[Message] | None = None) -> RunResult:
    """Run the loop until the model stops asking for tools, or the step budget runs out.
    One step = one model call plus the tools it asked for.

    check_final(text) is a gate on the final answer, run by a program: it returns None to accept,
    or a message saying what is wrong, which goes back to the model as a user turn. A prompt can
    only ask for a rule; this enforces it. After max_final_checks rejections the answer is
    accepted as it is (and the reward, which runs the same checks, will score it down).

    history continues an earlier conversation: the task is appended to it as a new user turn, and
    the list is extended in place. That is how a second message to the same agent, or a revise
    round, keeps everything the agent already read and said.

    on_event(kind, payload) is told everything that happens, as plain dicts:
    run_start, model_call, tool_call, model_error, run_end. Tracing and the live printer are
    both just listeners; the loop itself does not know about files or screens."""
    emit = on_event or (lambda kind, payload: None)
    by_name = {t.name: t for t in tools}
    specs = [t.spec for t in tools]
    messages = history if history is not None else []
    continued = len(messages)
    messages.append(Message("user", text=task))
    usage = {"input_tokens": 0, "output_tokens": 0}
    rejections = 0
    t_run = time.perf_counter()
    ms = lambda t0: round((time.perf_counter() - t0) * 1000, 1)  # noqa: E731

    emit("run_start", {"task": task, "system": system, "model": describe(model),
                       "tools": [t.name for t in tools], "max_steps": max_steps,
                       "continued_from": continued})

    def finish(stop_reason: str, steps: int, final_text: str = "", error: str | None = None):
        emit("run_end", {"stop_reason": stop_reason, "steps": steps, "usage": dict(usage),
                         "ms": ms(t_run), "final_text": final_text, "error": error})
        return RunResult(stop_reason, final_text, steps, messages, usage, error=error)

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        try:
            resp = model.complete(system, messages, specs)
        except ModelError as e:
            # An error may name its own stop reason ("budget", "quota"), so a report can tell
            # "we ran out" apart from "the provider broke".
            emit("model_error", {"step": step, "ms": ms(t0), "error": str(e)})
            return finish(getattr(e, "stop_reason", "model_error"), step, error=str(e))
        for k in usage:
            usage[k] += resp.usage.get(k, 0)
        messages.append(Message("assistant", text=resp.text, tool_calls=resp.tool_calls,
                                raw=resp.raw))
        emit("model_call", {"step": step, "ms": ms(t0), "usage": resp.usage, "text": resp.text,
                            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args}
                                           for c in resp.tool_calls]})

        if not resp.tool_calls:
            problem = check_final(resp.text) if check_final and rejections < max_final_checks \
                else None
            if problem is None:
                return finish("done", step, resp.text)
            rejections += 1
            emit("final_rejected", {"step": step, "attempt": rejections, "problem": problem})
            messages.append(Message("user", text=problem))
            continue
        for c in resp.tool_calls:
            t0 = time.perf_counter()
            out = execute(c, by_name)
            messages.append(out)
            emit("tool_call", {"step": step, "id": c.id, "name": c.name, "args": c.args,
                               "ms": ms(t0), "is_error": out.is_error, "output": out.text})

    return finish("max_steps", max_steps)
