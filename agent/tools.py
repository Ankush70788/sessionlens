"""The agent's tools: read_file, write_file and run.

A tool is a name, a description, a JSON schema for its arguments, and a Python function. The
model only ever sees the first three; the harness runs the function and sends back the text.

Path checks here are the *second* wall: they guard read_file and write_file, which run on the
host. They cannot guard `run`, because a shell command can name any path it likes. That is why
`run` goes through an executor, and the real one is the Docker sandbox (agent/sandbox).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .llm import ToolSpec
from .sandbox import HostExecutor

MAX_OUTPUT_CHARS = 20_000


class ToolError(Exception):
    """A failure the model should see and recover from (bad path, missing file, ...)."""


@dataclass
class Tool:
    spec: ToolSpec
    fn: Callable[[dict], str]

    @property
    def name(self) -> str:
        return self.spec.name


class Workspace:
    """The one folder the agent may touch. Every path the model gives is resolved against it."""

    def __init__(self, root: str | Path, readonly: tuple[str, ...] = ()):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"workspace {self.root} is not a directory")
        self.readonly = [(self.root / d).resolve() for d in readonly]

    def resolve(self, rel: str) -> Path:
        p = (self.root / rel).resolve()  # resolve() follows symlinks, so a link out is caught too
        if p != self.root and not p.is_relative_to(self.root):
            raise ToolError(f"path {rel!r} is outside the workspace")
        return p

    def resolve_writable(self, rel: str) -> Path:
        p = self.resolve(rel)
        if any(p == d or p.is_relative_to(d) for d in self.readonly):
            raise ToolError(f"path {rel!r} is read-only")
        return p


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the head and the tail: errors usually sit at the end of a long output."""
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars cut] ...\n{text[-half:]}"


def read_file_tool(ws: Workspace) -> Tool:
    def fn(args: dict) -> str:
        p = ws.resolve(args["path"])
        if not p.is_file():
            raise ToolError(f"no such file: {args['path']}")
        lines = p.read_text(errors="replace").splitlines()
        start = max(int(args.get("offset", 1)), 1)
        limit = int(args.get("limit", 400))
        chunk = lines[start - 1:start - 1 + limit]
        body = "\n".join(f"{i:>5}\t{line}" for i, line in enumerate(chunk, start))
        end = start - 1 + len(chunk)
        if end < len(lines):
            body += f"\n[showing lines {start}-{end} of {len(lines)}; pass offset={end + 1} for more]"
        return truncate(body) if body else "[empty file]"

    return Tool(ToolSpec(
        "read_file",
        "Read a text file in the workspace. Returns numbered lines, 400 at a time.",
        {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the workspace root."},
            "offset": {"type": "integer", "description": "First line to read, from 1."},
            "limit": {"type": "integer", "description": "Most lines to return (default 400)."}},
         "required": ["path"]}), fn)


def write_file_tool(ws: Workspace) -> Tool:
    def fn(args: dict) -> str:
        p = ws.resolve_writable(args["path"])
        if p.is_dir():
            raise ToolError(f"{args['path']} is a directory")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(args["content"])
        return f"wrote {len(args['content'])} chars to {args['path']}"

    return Tool(ToolSpec(
        "write_file",
        "Create or overwrite a text file in the workspace with the full new content.",
        {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the workspace root."},
            "content": {"type": "string", "description": "The complete file content."}},
         "required": ["path", "content"]}), fn)


def run_tool(executor, max_timeout: int = 300) -> Tool:
    def fn(args: dict) -> str:
        timeout = min(int(args.get("timeout", 120)), max_timeout)
        r = executor.exec(args["command"], timeout)
        if r.timed_out:
            raise ToolError(truncate(f"command timed out after {timeout}s and was killed\n"
                                     f"{r.stdout}{r.stderr}"))
        out = f"exit code: {r.exit_code}\n"
        if r.stdout:
            out += f"--- stdout ---\n{r.stdout}"
        if r.stderr:
            out += f"--- stderr ---\n{r.stderr}"
        return truncate(out)

    return Tool(ToolSpec(
        "run",
        "Run a shell command in the workspace root and return its exit code and output.",
        {"type": "object", "properties": {
            "command": {"type": "string", "description": "The shell command."},
            "timeout": {"type": "integer", "description": f"Seconds, at most {max_timeout}."}},
         "required": ["command"]}), fn)


def default_tools(ws: Workspace, allow_run: bool = False, executor=None) -> list[Tool]:
    """read_file and write_file always; run only if asked for. With allow_run and no executor,
    commands run on the host: fine for tests, never for a real model on a real task."""
    tools = [read_file_tool(ws), write_file_tool(ws)]
    if allow_run or executor is not None:
        tools.append(run_tool(executor or HostExecutor(ws.root)))
    return tools
