"""The agent loop. This is the whole idea of an agent, and it is short:

    ask the model -> it answers with text, or asks for tools
    if no tools were asked for -> it is done
    else run each tool, append the results, and ask again

Everything else in a harness (budgets, error handling, tracing, context management, sandboxing)
is built around these few lines.
"""
from __future__ import annotations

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
    stop_reason: str  # "done" | "max_steps" | "model_error"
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


def run_agent(model: Model, task: str, tools: list[Tool], system: str = DEFAULT_SYSTEM,
              max_steps: int = 30, on_event: Callable[[str, object], None] | None = None) -> RunResult:
    """Run the loop until the model stops asking for tools, or the step budget runs out.
    One step = one model call plus the tools it asked for."""
    emit = on_event or (lambda kind, payload: None)
    by_name = {t.name: t for t in tools}
    specs = [t.spec for t in tools]
    messages = [Message("user", text=task)]
    usage = {"input_tokens": 0, "output_tokens": 0}

    for step in range(1, max_steps + 1):
        try:
            resp = model.complete(system, messages, specs)
        except ModelError as e:
            emit("model_error", str(e))
            return RunResult("model_error", "", step, messages, usage, error=str(e))
        for k in usage:
            usage[k] += resp.usage.get(k, 0)
        messages.append(Message("assistant", text=resp.text, tool_calls=resp.tool_calls,
                                raw=resp.raw))
        emit("assistant", resp)

        if not resp.tool_calls:
            return RunResult("done", resp.text, step, messages, usage)
        for c in resp.tool_calls:
            out = execute(c, by_name)
            messages.append(out)
            emit("tool_result", out)

    return RunResult("max_steps", "", max_steps, messages, usage)
