"""Run the agent on a folder.

  python -m agent.cli --sessionlens "Improve macro-F1 on dev half A"   # fresh copy + Docker shell
  python -m agent.cli --workspace /path/to/folder "Add a docstring to hello.py"   # files only
  python -m agent.cli --workspace ... --run docker "..."   # shell inside the sandbox
  python -m agent.cli --workspace ... --run host "..."     # shell on THIS machine, unsandboxed
  python -m agent.cli --provider ollama ...

Reads GEMINI_API_KEY (and optional GEMINI_MODEL, OLLAMA_MODEL, OLLAMA_HOST) from the environment
or from a .env file in the current folder.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .budget import Budget, GovernedModel, limiter_for
from .llm import PROVIDERS, make_model
from .loop import run_agent
from .tools import Workspace, default_tools
from .sandbox import (DockerSandbox, HostExecutor, build_image, docker_available,
                      image_exists)
from .sandbox.stage import stage_workspace
from .trace import Tracer, fan_out


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].strip().strip("'\"")
            if v:  # an empty `KEY=` line must not override a default with ""
                os.environ.setdefault(k.strip(), v)


def short(text: str, n: int = 300) -> str:
    text = text.replace("\n", " ⏎ ")
    return text if len(text) <= n else text[:n] + " …"


def printer(kind: str, e: dict) -> None:
    if kind == "model_call":
        if e["text"]:
            print(f"\n🤖 {e['text']}")
        for c in e["tool_calls"]:
            print(f"  → {c['name']}({short(str(c['args']), 200)})")
    elif kind == "tool_call":
        mark = "✗" if e["is_error"] else "✓"
        print(f"    {mark} {short(e['output'])}")
    elif kind == "model_error":
        print(f"\n!! model error: {e['error']}")
    elif kind == "final_rejected":
        print(f"\n⛔ answer sent back by the harness ({e['attempt']}): {short(e['problem'], 400)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("task")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--workspace", help="an existing folder to work in")
    where.add_argument("--sessionlens", action="store_true",
                       help="stage a fresh copy of this repo (no test set, no dev half B)")
    ap.add_argument("--run", choices=["off", "host", "docker"], default=None,
                    help="where shell commands run (default: docker with --sessionlens, else off)")
    ap.add_argument("--provider", default="gemini", choices=PROVIDERS)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--max-calls", type=int, default=200,
                    help="model calls allowed for the whole run (protects free-tier daily quotas)")
    ap.add_argument("--runs-dir", default="runs", help="where traces are written")
    a = ap.parse_args(argv)
    run_mode = a.run or ("docker" if a.sessionlens else "off")

    load_dotenv()
    model = GovernedModel(make_model(a.provider, a.model), Budget(max_calls=a.max_calls),
                          limiter_for(a.provider))
    tracer = Tracer(a.runs_dir)
    if a.sessionlens:
        root = stage_workspace(tracer.dir / "workspace")
        print(f"staged workspace: {root}")
        ws = Workspace(root, readonly=("data",))
    else:
        ws = Workspace(a.workspace)

    executor = None
    if run_mode == "host":
        print("⚠️  shell commands will run on THIS machine, with no sandbox.", file=sys.stderr)
        executor = HostExecutor(ws.root)
    elif run_mode == "docker":
        if not docker_available():
            print("Docker is not running (try: colima start).", file=sys.stderr)
            return 2
        if not image_exists():
            print("building the sandbox image (first time only)...")
            build_image()
        executor = DockerSandbox(ws.root)

    try:
        result = run_agent(model, a.task, default_tools(ws, executor=executor),
                           max_steps=a.max_steps, on_event=fan_out(printer, tracer))
    finally:
        tracer.close()
        if executor is not None:
            executor.close()
    print(f"\n[{result.stop_reason}] steps={result.steps} "
          f"tokens in={result.usage['input_tokens']} out={result.usage['output_tokens']}")
    print(f"trace: {tracer.path}   (view: python -m agent.view {tracer.dir})")
    return 0 if result.stop_reason == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
