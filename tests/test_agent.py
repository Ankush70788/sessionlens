"""Tests for the agent loop, tools and provider translation. No network, no API key."""
import shlex
import sys

import pytest

from agent.llm import (FakeModel, Message, ModelError, ModelResponse, ToolCall, call,
                       from_gemini_response, from_ollama_response, post_json, say,
                       to_gemini_contents, to_ollama_messages)
from agent.loop import run_agent
from agent.tools import Workspace, default_tools, truncate


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "hello.py").write_text("print('hi')\n")
    return Workspace(tmp_path)


def last_tool_result(messages):
    return [m for m in messages if m.role == "tool"][-1]


# ---- the loop ---------------------------------------------------------------------------

def test_reads_writes_and_finishes(ws):
    model = FakeModel([
        call("read_file", path="hello.py"),
        call("write_file", path="hello.py", content="print('hello')\n"),
        say("Changed the greeting."),
    ])
    r = run_agent(model, "make it say hello", default_tools(ws, allow_run=False))
    assert r.stop_reason == "done" and r.steps == 3
    assert r.final_text == "Changed the greeting."
    assert (ws.root / "hello.py").read_text() == "print('hello')\n"
    # the second model call saw the file content from the first tool call
    assert "print('hi')" in last_tool_result(model.seen[1]).text


def test_model_reacts_to_tool_result(ws):
    def decide(messages):
        seen = last_tool_result(messages).text
        return say("found hi" if "hi" in seen else "not found")
    r = run_agent(FakeModel([call("read_file", path="hello.py"), decide]), "t",
                  default_tools(ws, allow_run=False))
    assert r.final_text == "found hi"


def test_stops_at_step_budget(ws):
    model = FakeModel([call("read_file", path="hello.py")] * 10)
    r = run_agent(model, "loop forever", default_tools(ws, allow_run=False), max_steps=3)
    assert r.stop_reason == "max_steps" and r.steps == 3 and len(model.seen) == 3


def test_model_error_ends_run_cleanly(ws):
    r = run_agent(FakeModel([]), "t", default_tools(ws, allow_run=False))
    assert r.stop_reason == "model_error" and "ran out" in r.error


def test_usage_is_summed(ws):
    model = FakeModel([
        ModelResponse("", [ToolCall("a", "read_file", {"path": "hello.py"})],
                      {"input_tokens": 10, "output_tokens": 2}),
        ModelResponse("done", [], {"input_tokens": 30, "output_tokens": 5}),
    ])
    r = run_agent(model, "t", default_tools(ws, allow_run=False))
    assert r.usage == {"input_tokens": 40, "output_tokens": 7}


@pytest.mark.parametrize("bad_call, expected", [
    (call("delete_everything"), "unknown tool"),
    (call("read_file"), "missing required argument(s): path"),
    (call("read_file", path="hello.py", color="red"), "unknown argument(s): color"),
    (call("read_file", path=42), "must be of type string"),
    (call("read_file", path="nope.py"), "no such file"),
    (call("read_file", path="../outside.txt"), "outside the workspace"),
])
def test_bad_calls_become_errors_the_model_sees(ws, bad_call, expected):
    model = FakeModel([bad_call, say("ok")])
    r = run_agent(model, "t", default_tools(ws, allow_run=False))
    res = last_tool_result(model.seen[1])
    assert r.stop_reason == "done"  # the run carries on after a bad call
    assert res.is_error and expected in res.text


def test_run_tool_absent_unless_allowed(ws):
    assert "run" not in [t.name for t in default_tools(ws, allow_run=False)]
    assert "run" in [t.name for t in default_tools(ws, allow_run=True)]


# ---- tools ------------------------------------------------------------------------------

def test_workspace_blocks_symlink_escape(tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("s3cret")
    root = tmp_path / "ws"
    root.mkdir()
    (root / "link.txt").symlink_to(outside)
    model = FakeModel([call("read_file", path="link.txt"), say("ok")])
    run_agent(model, "t", default_tools(Workspace(root), allow_run=False))
    res = last_tool_result(model.seen[1])
    assert res.is_error and "s3cret" not in res.text


def test_read_file_pages_long_files(ws):
    (ws.root / "long.txt").write_text("\n".join(f"line {i}" for i in range(1, 1001)))
    model = FakeModel([call("read_file", path="long.txt", offset=401, limit=2), say("ok")])
    run_agent(model, "t", default_tools(ws, allow_run=False))
    text = last_tool_result(model.seen[1]).text
    assert "line 401" in text and "line 402" in text and "line 403" not in text
    assert "offset=403" in text


def test_write_file_creates_folders(ws):
    run_agent(FakeModel([call("write_file", path="a/b/c.txt", content="x"), say("ok")]), "t",
              default_tools(ws, allow_run=False))
    assert (ws.root / "a/b/c.txt").read_text() == "x"


def test_run_tool_reports_exit_code_and_output(ws):
    model = FakeModel([call("run", command=f"{shlex.quote(sys.executable)} hello.py; exit 3"), say("ok")])
    run_agent(model, "t", default_tools(ws, allow_run=True))
    text = last_tool_result(model.seen[1]).text
    assert "exit code: 3" in text and "hi" in text


def test_run_tool_timeout(ws):
    model = FakeModel([call("run", command="sleep 5", timeout=1), say("ok")])
    run_agent(model, "t", default_tools(ws, allow_run=True))
    res = last_tool_result(model.seen[1])
    assert res.is_error and "timed out" in res.text


def test_truncate_keeps_head_and_tail():
    t = truncate("A" * 100 + "B" * 100, limit=50)
    assert t.startswith("A" * 25) and t.endswith("B" * 25) and "chars cut" in t


# ---- provider translation ---------------------------------------------------------------

def test_gemini_translation_groups_tool_results():
    msgs = [
        Message("user", text="task"),
        Message("assistant", tool_calls=[ToolCall("1", "read_file", {"path": "a"}),
                                         ToolCall("2", "read_file", {"path": "b"})]),
        Message("tool", text="A", tool_call_id="1", tool_name="read_file"),
        Message("tool", text="nope", tool_call_id="2", tool_name="read_file", is_error=True),
    ]
    c = to_gemini_contents(msgs)
    assert [x["role"] for x in c] == ["user", "model", "user"]
    assert len(c[1]["parts"]) == 2 and len(c[2]["parts"]) == 2
    assert c[2]["parts"][1]["functionResponse"]["response"] == {"error": "nope"}


def test_gemini_echoes_raw_parts():
    raw = [{"functionCall": {"name": "x", "args": {}}, "thoughtSignature": "abc"}]
    c = to_gemini_contents([Message("assistant", raw=raw)])
    assert c[0]["parts"] is raw


def test_gemini_response_parsing():
    data = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True},
        {"text": "Reading it."},
        {"functionCall": {"name": "read_file", "args": {"path": "a"}}}]}}],
        "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 4,
                          "thoughtsTokenCount": 3}}
    r = from_gemini_response(data)
    assert r.text == "Reading it."
    assert [(c.name, c.args) for c in r.tool_calls] == [("read_file", {"path": "a"})]
    assert r.usage == {"input_tokens": 11, "output_tokens": 7}
    with pytest.raises(ModelError):
        from_gemini_response({"promptFeedback": {"blockReason": "SAFETY"}})


def test_ollama_translation_round_trip():
    msgs = [Message("user", text="t"),
            Message("assistant", tool_calls=[ToolCall("1", "run", {"command": "ls"})]),
            Message("tool", text="bad", tool_name="run", is_error=True)]
    out = to_ollama_messages("sys", msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[2]["tool_calls"][0]["function"] == {"name": "run", "arguments": {"command": "ls"}}
    assert out[3] == {"role": "tool", "content": "ERROR: bad", "tool_name": "run"}
    r = from_ollama_response({"message": {"content": "", "tool_calls": [
        {"function": {"name": "run", "arguments": '{"command": "ls"}'}}]},
        "prompt_eval_count": 5, "eval_count": 2})
    assert r.tool_calls[0].args == {"command": "ls"} and r.usage["input_tokens"] == 5


def test_post_json_retries_rate_limits(monkeypatch):
    import httpx
    codes = iter([429, 503, 200])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(
        next(codes), json={"ok": True}, request=httpx.Request("POST", "http://x")))
    waits = []
    assert post_json("http://x", {}, {}, 1, sleep=waits.append) == {"ok": True}
    assert waits == [2.0, 4.0]


def test_post_json_gives_up_on_client_error(monkeypatch):
    import httpx
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(
        400, text="bad request", request=httpx.Request("POST", "http://x")))
    with pytest.raises(ModelError, match="HTTP 400"):
        post_json("http://x", {}, {}, 1, sleep=lambda s: None)
