"""The model interface: one method, `complete`, that every provider implements.

The loop never talks to Gemini or Ollama directly. It speaks this small, provider-neutral format
(Message, ToolCall, ModelResponse), and each provider translates it to and from its own API.
That is what lets you swap Gemini for a local model when the free tier runs out.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Message:
    """One entry of the conversation.

    role "user": the task (or any human text).
    role "assistant": what the model said, and the tools it asked for.
    role "tool": the result of one tool call, matched to it by tool_call_id.
    """
    role: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False
    raw: Any = None  # the provider's own form of an assistant turn, sent back unchanged


@dataclass
class ToolSpec:
    """What the model is told about a tool: a name, what it does, and a JSON schema for its args."""
    name: str
    description: str
    parameters: dict


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: dict = field(default_factory=dict)  # {"input_tokens": int, "output_tokens": int}
    raw: Any = None


class Model(Protocol):
    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelResponse: ...


class ModelError(RuntimeError):
    pass


_ids = itertools.count(1)


def new_call_id() -> str:
    return f"call_{next(_ids)}"


# --------------------------------------------------------------------------------------------
# Fake model: a scripted stand-in, so the loop can be tested without a network or an API key.
# --------------------------------------------------------------------------------------------

Step = ModelResponse | Callable[[list[Message]], ModelResponse]


class FakeModel:
    """Plays back a script of responses. A script entry may be a function of the conversation so
    far, which lets a test react to a tool result. Every call is recorded in `seen`."""

    def __init__(self, script: list[Step]):
        self.script = list(script)
        self.seen: list[list[Message]] = []

    def complete(self, system, messages, tools):
        self.seen.append(list(messages))
        if not self.script:
            raise ModelError("FakeModel script ran out")
        step = self.script.pop(0)
        return step(messages) if callable(step) else step


def say(text: str) -> ModelResponse:
    return ModelResponse(text=text, tool_calls=[])


def call(name: str, **args) -> ModelResponse:
    return ModelResponse(text="", tool_calls=[ToolCall(new_call_id(), name, args)])


# --------------------------------------------------------------------------------------------
# Shared HTTP helper: retries on rate limits and server errors, with exponential backoff.
# --------------------------------------------------------------------------------------------

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT = 120.0  # a server asking us to wait longer than this is not a blip


class QuotaExhausted(ModelError):
    """A quota that will not come back within this run (e.g. free-tier requests per day).
    Retrying is pointless, so the loop stops at once with stop_reason "quota"."""
    stop_reason = "quota"


def log_retry(msg: str) -> None:
    """Retries used to be silent, so a run looked frozen for minutes. Replaceable (tests, UIs)."""
    print(f"  ⟳ {msg}", file=sys.stderr, flush=True)


def quota_details(r: httpx.Response) -> tuple[list[str], float | None]:
    """Google puts the quota id and the wait it wants in error.details; others may not."""
    try:
        details = r.json()["error"].get("details", [])
    except Exception:
        return [], None
    ids, delay = [], None
    for d in details:
        ids += [v.get("quotaId", "") for v in d.get("violations", []) or []]
        if "retryDelay" in d:
            try:
                delay = float(str(d["retryDelay"]).rstrip("s"))
            except ValueError:
                pass
    if delay is None and r.headers.get("retry-after", "").isdigit():
        delay = float(r.headers["retry-after"])
    return ids, delay


def post_json(url: str, body: dict, headers: dict, timeout: float, retries: int = 5,
              sleep: Callable[[float], None] = time.sleep,
              on_retry: Callable[[str], None] | None = None) -> dict:
    """POST with retries on rate limits, server errors and network errors. A 429 for a daily
    quota, or one asking to wait more than MAX_RETRY_WAIT, raises QuotaExhausted instead."""
    say = on_retry or log_retry
    delay = 2.0
    for attempt in range(retries + 1):
        wait = delay
        try:
            r = httpx.post(url, json=body, headers=headers, timeout=timeout)
        except httpx.TransportError as e:
            if attempt == retries:
                raise ModelError(f"network error: {e}") from e
            why = f"{type(e).__name__}"
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                ids, asked = quota_details(r)
                if any("PerDay" in i for i in ids) or (asked or 0) > MAX_RETRY_WAIT:
                    hours = f", resets in ~{asked / 3600:.1f} h" if asked else ""
                    raise QuotaExhausted(
                        f"quota exhausted ({', '.join(ids) or 'HTTP 429'}{hours}). Wait, or "
                        f"switch to a model with its own quota (python -m agent.models).")
                wait = max(delay, asked or 0)
            if r.status_code not in RETRY_STATUS or attempt == retries:
                raise ModelError(f"HTTP {r.status_code}: {r.text[:500]}")
            why = f"HTTP {r.status_code}"
        say(f"{why}; retry {attempt + 1}/{retries} in {wait:.0f}s")
        sleep(wait)
        delay = min(delay * 2, 60.0)
    raise ModelError("unreachable")


# --------------------------------------------------------------------------------------------
# Gemini (REST generateContent).
# --------------------------------------------------------------------------------------------

def to_gemini_contents(messages: list[Message]) -> list[dict]:
    """Gemini has two roles, "user" and "model". Tool results are "user" turns made of
    functionResponse parts, and all results for one model turn go into a single user turn."""
    contents: list[dict] = []
    for m in messages:
        if m.role == "user":
            contents.append({"role": "user", "parts": [{"text": m.text}]})
        elif m.role == "assistant":
            if m.raw is not None:  # echo the model's own parts back (keeps thought signatures)
                contents.append({"role": "model", "parts": m.raw})
                continue
            parts = [{"text": m.text}] if m.text else []
            parts += [{"functionCall": {"name": c.name, "args": c.args}} for c in m.tool_calls]
            contents.append({"role": "model", "parts": parts})
        elif m.role == "tool":
            key = "error" if m.is_error else "output"
            part = {"functionResponse": {"name": m.tool_name, "response": {key: m.text}}}
            prev = contents[-1] if contents else None
            if prev and prev["role"] == "user" and all("functionResponse" in p for p in prev["parts"]):
                prev["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
    return contents


def from_gemini_response(data: dict) -> ModelResponse:
    cands = data.get("candidates") or []
    if not cands:
        raise ModelError(f"no candidates: {json.dumps(data)[:500]}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    calls = [ToolCall(p["functionCall"].get("id") or new_call_id(), p["functionCall"]["name"],
                      p["functionCall"].get("args") or {})
             for p in parts if "functionCall" in p]
    u = data.get("usageMetadata") or {}
    usage = {"input_tokens": u.get("promptTokenCount", 0),
             "output_tokens": u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)}
    return ModelResponse(text=text, tool_calls=calls, usage=usage, raw=parts)


class GeminiModel:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 120):
        # The default is the last id confirmed in this repo. To move to a newer one (the plan
        # is Gemini 3.5), run `python -m agent.models` and set GEMINI_MODEL to the exact id.
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ModelError("GEMINI_API_KEY is not set (put it in .env)")
        if not self.model or any(c in self.model for c in " #\t\n"):
            raise ModelError(f"GEMINI_MODEL looks broken: {self.model!r} (a comment or space "
                             f"in .env?). List valid ids with: python -m agent.models")
        self.timeout = timeout

    def complete(self, system, messages, tools):
        body: dict = {"contents": to_gemini_contents(messages)}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [{"functionDeclarations": [
                {"name": t.name, "description": t.description, "parameters": t.parameters}
                for t in tools]}]
        try:
            data = post_json(self.URL.format(model=self.model), body,
                             {"x-goog-api-key": self.api_key}, self.timeout)
        except ModelError as e:
            if str(e).startswith("HTTP 404"):
                raise ModelError(f"model {self.model!r} not found (HTTP 404): check GEMINI_MODEL; "
                                 f"list ids with python -m agent.models") from e
            raise
        return from_gemini_response(data)


# --------------------------------------------------------------------------------------------
# Ollama (local, /api/chat).
# --------------------------------------------------------------------------------------------

def to_ollama_messages(system: str, messages: list[Message]) -> list[dict]:
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.text})
        elif m.role == "assistant":
            msg: dict = {"role": "assistant", "content": m.text}
            if m.tool_calls:
                msg["tool_calls"] = [{"function": {"name": c.name, "arguments": c.args}}
                                     for c in m.tool_calls]
            out.append(msg)
        elif m.role == "tool":
            content = f"ERROR: {m.text}" if m.is_error else m.text
            out.append({"role": "tool", "content": content, "tool_name": m.tool_name})
    return out


def from_ollama_response(data: dict) -> ModelResponse:
    msg = data.get("message") or {}
    calls = []
    for c in msg.get("tool_calls") or []:
        args = c["function"].get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        calls.append(ToolCall(new_call_id(), c["function"]["name"], args))
    usage = {"input_tokens": data.get("prompt_eval_count", 0),
             "output_tokens": data.get("eval_count", 0)}
    return ModelResponse(text=msg.get("content", ""), tool_calls=calls, usage=usage)


class OllamaModel:
    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 600):
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen3:8b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def complete(self, system, messages, tools):
        body = {"model": self.model, "stream": False,
                "messages": to_ollama_messages(system, messages),
                "tools": [{"type": "function", "function": {
                    "name": t.name, "description": t.description, "parameters": t.parameters}}
                    for t in tools]}
        return from_ollama_response(post_json(f"{self.host}/api/chat", body, {}, self.timeout))


def list_gemini_models(api_key: str | None = None) -> list[dict]:
    """The models this key may call with generateContent: use it to find the exact id of a
    new model (e.g. a 3.5 release) instead of guessing, then put it in GEMINI_MODEL."""
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ModelError("GEMINI_API_KEY is not set (put it in .env)")
    out, token = [], None
    while True:
        params = {"pageSize": 1000, **({"pageToken": token} if token else {})}
        r = httpx.get("https://generativelanguage.googleapis.com/v1beta/models",
                      params=params, headers={"x-goog-api-key": key}, timeout=30)
        if r.status_code != 200:
            raise ModelError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        out += [m for m in data.get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])]
        token = data.get("nextPageToken")
        if not token:
            return out


# --------------------------------------------------------------------------------------------
# OpenAI-compatible chat completions: Groq, OpenRouter, LM Studio, vLLM, ... Many free tiers
# speak this format, which gives a judge from a different model family than the worker.
# --------------------------------------------------------------------------------------------

def to_openai_messages(system: str, messages: list[Message]) -> list[dict]:
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.text})
        elif m.role == "assistant":
            msg: dict = {"role": "assistant", "content": m.text or None}
            if m.tool_calls:
                msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {
                    "name": c.name, "arguments": json.dumps(c.args)}} for c in m.tool_calls]
            out.append(msg)
        elif m.role == "tool":
            content = f"ERROR: {m.text}" if m.is_error else m.text
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": content})
    return out


def from_openai_response(data: dict) -> ModelResponse:
    choices = data.get("choices") or []
    if not choices:
        raise ModelError(f"no choices: {json.dumps(data)[:500]}")
    msg = choices[0].get("message") or {}
    calls = []
    for c in msg.get("tool_calls") or []:
        raw = c["function"].get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            # Pass the broken JSON on: check_args turns it into an error the model can fix.
            args = {"_invalid_json": raw}
        calls.append(ToolCall(c.get("id") or new_call_id(), c["function"]["name"], args))
    u = data.get("usage") or {}
    usage = {"input_tokens": u.get("prompt_tokens", 0),
             "output_tokens": u.get("completion_tokens", 0)}
    return ModelResponse(text=msg.get("content") or "", tool_calls=calls, usage=usage)


# provider -> (base url, env var holding the key, env var holding the model id). No default
# model ids on purpose: free model lists change every few weeks, so you name one yourself.
OPENAI_COMPAT = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OPENROUTER_MODEL"),
    "openai": (os.environ.get("OPENAI_COMPAT_BASE_URL", ""), "OPENAI_COMPAT_API_KEY",
               "OPENAI_COMPAT_MODEL"),
}


class OpenAICompatModel:
    def __init__(self, provider: str, model: str | None = None, timeout: float = 120):
        base, key_env, model_env = OPENAI_COMPAT[provider]
        if provider == "openai":
            base = os.environ.get("OPENAI_COMPAT_BASE_URL", base)
        self.provider = provider
        self.base = base.rstrip("/")
        self.model = model or os.environ.get(model_env)
        self.api_key = os.environ.get(key_env, "")
        if not self.base:
            raise ModelError("OPENAI_COMPAT_BASE_URL is not set")
        if not self.model:
            raise ModelError(f"no model for {provider}: pass --model or set {model_env}")
        if not self.api_key and provider != "openai":
            raise ModelError(f"{key_env} is not set (put it in .env)")
        self.timeout = timeout

    def complete(self, system, messages, tools):
        body: dict = {"model": self.model, "messages": to_openai_messages(system, messages)}
        if tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools]
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        return from_openai_response(
            post_json(f"{self.base}/chat/completions", body, headers, self.timeout))


PROVIDERS = ("gemini", "ollama", *OPENAI_COMPAT)


def make_model(provider: str, model: str | None = None) -> Model:
    if provider == "gemini":
        return GeminiModel(model)
    if provider == "ollama":
        return OllamaModel(model)
    if provider in OPENAI_COMPAT:
        return OpenAICompatModel(provider, model)
    raise ValueError(f"unknown provider {provider!r} (use one of: {', '.join(PROVIDERS)})")
