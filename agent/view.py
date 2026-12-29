"""Look at traces in the terminal.

  python -m agent.view                 # the latest run, step by step
  python -m agent.view runs/<run_id>   # one run
  python -m agent.view --list          # every run, one line each
  python -m agent.view --full ...      # don't shorten texts and tool outputs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .trace import load, summarize


def short(text, n: int | None) -> str:
    text = str(text).replace("\n", " ⏎ ")
    return text if n is None or len(text) <= n else text[:n] + " …"


def secs(ms) -> str:
    return "?" if ms is None else f"{ms / 1000:.1f}s"


def render_run(events: list[dict], full: bool = False) -> str:
    n = None if full else 160
    s = summarize(events)
    out = [f"run {s['run_id']}  model={s['model']}",
           f"task: {short(s['task'], None if full else 300)}", ""]
    team = len({e.get("agent_id") for e in events if e.get("agent_id")}) > 1
    for e in events:
        k = e["kind"]
        if team and k in ("run_start", "run_end") and e.get("parent_id"):
            verb = "starts" if k == "run_start" else f"ends [{e['stop_reason']}]"
            out.append(f"── {e['agent_id']} {verb} (asked by {e['parent_id']})")
            continue
        if team and k in ("model_call", "model_error"):
            out.append(f"[{e.get('agent_id', '?')}]")
        if k == "model_call":
            u = e["usage"]
            out.append(f"step {e['step']:>2}  model {secs(e['ms'])}  "
                       f"in={u.get('input_tokens', 0)} out={u.get('output_tokens', 0)}")
            if e["text"]:
                out.append(f"         🤖 {short(e['text'], n)}")
        elif k == "tool_call":
            mark = "✗" if e["is_error"] else "✓"
            out.append(f"         → {e['name']}({short(e['args'], 120 if n else None)})  "
                       f"{secs(e['ms'])}")
            out.append(f"           {mark} {short(e['output'], n)}")
        elif k == "message":
            out.append(f"  ✉  {e['from']} → {e['to']}: {short(e['text'], n)}")
        elif k == "reply":
            out.append(f"  ↩  {e['from']} → {e['to']}: {short(e['text'], n)}")
        elif k == "reward":
            comps = {a: b for a, b in e["components"].items() if b is not None}
            out.append(f"  🏅 {e['mode']} round {e['round']} ({e['of']}): {e['score']:.2f} "
                       f"[{e['verdict']}] {comps}")
        elif k == "final_rejected":
            out.append(f"         ⛔ answer sent back ({e['attempt']}): {short(e['problem'], n)}")
        elif k == "model_error":
            out.append(f"step {e['step']:>2}  !! model error: {short(e['error'], n)}")
    out += ["", f"[{s['stop_reason']}] steps={s['steps']} tools={s['tool_calls']} "
                f"tool_errors={s['tool_errors']} tokens in={s['input_tokens']} "
                f"out={s['output_tokens']} time={secs(s['total_ms'])} "
                f"(model {secs(s['model_ms'])}, tools {secs(s['tool_ms'])})"]
    for name, t in sorted(s["by_tool"].items()):
        out.append(f"  {name:<12} calls={t['calls']:<3} errors={t['errors']:<3} "
                   f"time={secs(t['ms'])}")
    if team:
        for aid, a in s["by_agent"].items():
            out.append(f"  {aid:<16} model_calls={a['model_calls']:<4} tokens={a['tokens']:<8} "
                       f"parent={a['parent_id'] or '-'}")
    return "\n".join(out)


def render_list(runs_dir: Path) -> str:
    rows = ["run_id                  stop         steps  tools  errs  tok_in  tok_out  time   task"]
    for d in sorted(p for p in runs_dir.iterdir() if (p / "trace.jsonl").exists()):
        s = summarize(load(d))
        rows.append(f"{d.name:<23} {s['stop_reason']:<12} {s['steps']:>5}  {s['tool_calls']:>5}  "
                    f"{s['tool_errors']:>4}  {s['input_tokens']:>6}  {s['output_tokens']:>7}  "
                    f"{secs(s['total_ms']):>5}  {short(s['task'], 50)}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run", nargs="?", help="run folder or trace.jsonl (default: latest)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args(argv)

    runs_dir = Path(a.runs_dir)
    if a.list:
        print(render_list(runs_dir) if runs_dir.is_dir() else f"no runs in {runs_dir}")
        return 0
    target = Path(a.run) if a.run else None
    if target is None:
        runs = sorted(p for p in runs_dir.glob("*") if (p / "trace.jsonl").exists()) \
            if runs_dir.is_dir() else []
        if not runs:
            print(f"no runs in {runs_dir}", file=sys.stderr)
            return 1
        target = runs[-1]
    print(render_run(load(target), a.full))
    return 0


if __name__ == "__main__":
    sys.exit(main())
