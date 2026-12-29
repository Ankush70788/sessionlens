"""Check that everything the agents need is set up, and say how to fix what is not.

  python -m agent.doctor            # checks keys, models, search, judge, Docker
  python -m agent.doctor --offline  # only what needs no network call

Each live check costs at most one tiny request.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

from .llm import Message, list_gemini_models, make_model
from .reward import family

OK, BAD, WARN = "✓", "✗", "!"


def check_env_file() -> tuple[str, str]:
    if Path(".env").is_file():
        return OK, ".env found"
    return BAD, ".env missing: cp .env.example .env, then fill it in"


def check_gemini(live: bool) -> tuple[str, str]:
    if not os.environ.get("GEMINI_API_KEY"):
        return BAD, "GEMINI_API_KEY empty: get one at https://aistudio.google.com/apikey"
    model = os.environ.get("GEMINI_MODEL")
    if not live:
        return (OK if model else WARN), f"key set; GEMINI_MODEL={model or '(unset: default used)'}"
    try:
        ids = [m["name"].removeprefix("models/") for m in list_gemini_models()]
    except Exception as e:
        return BAD, f"key rejected or network error: {e}"
    if not model:
        return WARN, ("key works, but GEMINI_MODEL is empty. Pick one from: "
                      "python -m agent.models 3.5")
    if model not in ids:
        close = [i for i in ids if model.split("-")[1] in i][:5] if "-" in model else []
        return BAD, f"GEMINI_MODEL={model} is not available to this key. Close: {close}"
    try:
        r = make_model("gemini", model).complete("", [Message("user", "Reply with: OK")], [])
        return OK, f"{model} answered: {r.text.strip()[:30]!r}"
    except Exception as e:
        return BAD, f"{model} listed but the call failed: {e}"


def check_search(live: bool) -> tuple[str, str]:
    from .web import make_search
    try:
        backend = make_search()
    except Exception:
        return BAD, ("no search key: get TAVILY_API_KEY at https://app.tavily.com "
                     "(or BRAVE_API_KEY)")
    if not live:
        return OK, f"{backend.name} key set"
    try:
        hits = backend.search("GoEmotions dataset", 2)
        return OK, f"{backend.name} works ({len(hits)} results)"
    except Exception as e:
        return BAD, f"{backend.name} search failed: {e}"


def judge_config() -> tuple[str, str] | None:
    """The judge provider the user configured, in the order the reward CLI suggests."""
    for provider, env in (("ollama", "OLLAMA_MODEL"), ("groq", "GROQ_MODEL"),
                          ("openrouter", "OPENROUTER_MODEL")):
        if os.environ.get(env):
            return provider, os.environ[env]
    return None


def check_judge(live: bool) -> tuple[str, str]:
    cfg = judge_config()
    if cfg is None:
        return BAD, ("no judge: set OLLAMA_MODEL (after `ollama pull <model>`), or "
                     "GROQ_API_KEY+GROQ_MODEL, or OPENROUTER_API_KEY+OPENROUTER_MODEL")
    provider, model = cfg
    worker = os.environ.get("GEMINI_MODEL", "gemini")
    if family(model) and family(model) == family(worker):
        return BAD, f"judge {model} is the same family as the worker {worker}: pick another"
    if provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        try:
            tags = httpx.get(f"{host}/api/tags", timeout=5).json().get("models", [])
        except Exception:
            return BAD, "Ollama is not running: open the Ollama app or run `ollama serve`"
        names = {t["name"] for t in tags} | {t["name"].removesuffix(":latest") for t in tags}
        if model not in names:
            return BAD, f"Ollama has no {model}: run `ollama pull {model}`"
    if not live:
        return OK, f"{provider}:{model}"
    try:
        r = make_model(provider, model).complete("", [Message("user", "Reply with: OK")], [])
        return OK, f"{provider}:{model} answered: {r.text.strip()[:30]!r}"
    except Exception as e:
        return BAD, f"{provider}:{model} failed: {e}"


def check_docker() -> tuple[str, str]:
    from .sandbox import docker_available, image_exists
    if not docker_available():
        return WARN, "Docker not running (needed only for the coder): colima start"
    if not image_exists():
        return WARN, "sandbox image not built yet: built automatically on the first coder run"
    return OK, "Docker up, sandbox image present"


def main(argv: list[str] | None = None) -> int:
    from .cli import load_dotenv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    load_dotenv()
    live = not a.offline
    checks = [(".env", check_env_file()), ("worker (Gemini)", check_gemini(live)),
              ("web search", check_search(live)), ("judge", check_judge(live)),
              ("sandbox", check_docker())]
    for name, (mark, msg) in checks:
        print(f"{mark} {name:<16} {msg}")
    bad = [n for n, (m, _) in checks if m == BAD]
    print("\nall set" if not bad else f"\nfix: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
