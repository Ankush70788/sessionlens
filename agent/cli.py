"""Run the agent on a folder.

  python -m agent.cli --workspace /path/to/folder "Add a docstring to hello.py"
  python -m agent.cli --workspace ... --provider ollama "..."
  python -m agent.cli --workspace ... --allow-host-run "..."   # also gives it a shell, UNSANDBOXED

Reads GEMINI_API_KEY (and optional GEMINI_MODEL, OLLAMA_MODEL, OLLAMA_HOST) from the environment
or from a .env file in the current folder.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .llm import make_model
from .loop import run_agent
from .tools import Workspace, default_tools


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def short(text: str, n: int = 300) -> str:
    text = text.replace("\n", " ⏎ ")
    return text if len(text) <= n else text[:n] + " …"


def printer(kind: str, payload) -> None:
    if kind == "assistant":
        if payload.text:
            print(f"\n🤖 {payload.text}")
        for c in payload.tool_calls:
            print(f"  → {c.name}({short(str(c.args), 200)})")
    elif kind == "tool_result":
        mark = "✗" if payload.is_error else "✓"
        print(f"    {mark} {short(payload.text)}")
    elif kind == "model_error":
        print(f"\n!! model error: {payload}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("task")
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--provider", default="gemini", choices=["gemini", "ollama"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--allow-host-run", action="store_true",
                    help="give the agent a shell on THIS machine (no sandbox until step 3)")
    a = ap.parse_args(argv)

    load_dotenv()
    if a.allow_host_run:
        print("⚠️  run tool enabled with NO sandbox: commands execute on this machine.",
              file=sys.stderr)
    result = run_agent(make_model(a.provider, a.model), a.task,
                       default_tools(Workspace(a.workspace), a.allow_host_run),
                       max_steps=a.max_steps, on_event=printer)
    print(f"\n[{result.stop_reason}] steps={result.steps} "
          f"tokens in={result.usage['input_tokens']} out={result.usage['output_tokens']}")
    return 0 if result.stop_reason == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
