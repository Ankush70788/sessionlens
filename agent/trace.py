"""Tracing: write every event of a run to runs/<run_id>/trace.jsonl, one JSON object per line.

Why JSON lines: a run that crashes halfway still leaves every line written before the crash, a
file can be appended to as the run goes, and `grep`, `jq` or pandas can all read it.

A trace is the raw material for everything later: debugging a run, computing eval metrics
(steps, tokens, latency, tool errors), and the v2 meta-agent that reads failures to improve
the harness.
"""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


class Tracer:
    """An on_event listener that appends each event to a JSONL file and flushes it at once."""

    def __init__(self, runs_dir: str | Path = "runs", run_id: str | None = None):
        self.run_id = run_id or new_run_id()
        self.dir = Path(runs_dir) / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.path = self.dir / "trace.jsonl"
        self._f = self.path.open("a")

    def __call__(self, kind: str, payload: dict) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "run_id": self.run_id, "kind": kind, **payload}
        self._f.write(json.dumps(rec, default=str) + "\n")
        self._f.flush()
        if kind == "run_end":
            self.close()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


def fan_out(*listeners: Callable[[str, dict], None] | None) -> Callable[[str, dict], None]:
    """Combine listeners, e.g. the live printer and the tracer."""
    active = [f for f in listeners if f is not None]

    def emit(kind: str, payload: dict) -> None:
        for f in active:
            f(kind, payload)
    return emit


def load(path: str | Path) -> list[dict]:
    """Read a trace. Accepts a trace.jsonl path or its run folder. Skips a torn last line."""
    p = Path(path)
    if p.is_dir():
        p = p / "trace.jsonl"
    events = []
    for line in p.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return events


def summarize(events: list[dict]) -> dict:
    """The numbers you compare runs by. Works on an unfinished trace too."""
    start = next((e for e in events if e["kind"] == "run_start"), {})
    end = next((e for e in events if e["kind"] == "run_end"), None)
    model_calls = [e for e in events if e["kind"] == "model_call"]
    tool_calls = [e for e in events if e["kind"] == "tool_call"]
    by_tool: dict[str, dict] = {}
    for t in tool_calls:
        s = by_tool.setdefault(t["name"], {"calls": 0, "errors": 0, "ms": 0.0})
        s["calls"] += 1
        s["errors"] += int(t["is_error"])
        s["ms"] += t["ms"]
    return {
        "run_id": start.get("run_id"),
        "task": start.get("task"),
        "model": start.get("model"),
        "stop_reason": end["stop_reason"] if end else "unfinished",
        "steps": end["steps"] if end else len(model_calls),
        "input_tokens": sum(e["usage"].get("input_tokens", 0) for e in model_calls),
        "output_tokens": sum(e["usage"].get("output_tokens", 0) for e in model_calls),
        "model_ms": round(sum(e["ms"] for e in model_calls), 1),
        "tool_ms": round(sum(t["ms"] for t in tool_calls), 1),
        "total_ms": end["ms"] if end else None,
        "tool_calls": len(tool_calls),
        "tool_errors": sum(int(t["is_error"]) for t in tool_calls),
        "by_tool": by_tool,
    }
