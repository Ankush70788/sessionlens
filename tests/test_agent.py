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


# ---- tracing ----------------------------------------------------------------------------

from agent.trace import Tracer, fan_out, load, summarize  # noqa: E402
from agent.view import render_list, render_run  # noqa: E402


def traced_run(ws, tmp_path, script, **kw):
    tracer = Tracer(tmp_path / "runs")
    r = run_agent(FakeModel(script), "fix hello", default_tools(ws, allow_run=False),
                  on_event=tracer, **kw)
    return r, tracer, load(tracer.dir)


def test_trace_records_every_event_in_order(ws, tmp_path):
    r, tracer, ev = traced_run(ws, tmp_path, [
        ModelResponse("", [ToolCall("a", "read_file", {"path": "hello.py"}),
                           ToolCall("b", "read_file", {"path": "missing.py"})],
                      {"input_tokens": 10, "output_tokens": 3}),
        ModelResponse("Done.", [], {"input_tokens": 25, "output_tokens": 4}),
    ])
    assert [e["kind"] for e in ev] == ["run_start", "model_call", "tool_call", "tool_call",
                                       "model_call", "run_end"]
    assert all(e["run_id"] == tracer.run_id for e in ev)
    assert ev[0]["tools"] == ["read_file", "write_file"] and ev[0]["model"] == "FakeModel"
    assert ev[2]["step"] == 1 and "print('hi')" in ev[2]["output"]
    assert ev[3]["is_error"] and ev[-1]["stop_reason"] == "done"
    assert all(e["ms"] >= 0 for e in ev if "ms" in e)

    s = summarize(ev)
    assert (s["steps"], s["tool_calls"], s["tool_errors"]) == (2, 2, 1)
    assert (s["input_tokens"], s["output_tokens"]) == (35, 7)
    assert s["by_tool"]["read_file"]["errors"] == 1


def test_trace_of_failed_runs(ws, tmp_path):
    _, _, ev = traced_run(ws, tmp_path, [call("read_file", path="hello.py")] * 5, max_steps=2)
    assert summarize(ev)["stop_reason"] == "max_steps"
    _, _, ev = traced_run(ws, tmp_path, [])
    assert ev[-2]["kind"] == "model_error" and summarize(ev)["stop_reason"] == "model_error"


def test_unfinished_trace_still_loads(ws, tmp_path):
    _, tracer, _ = traced_run(ws, tmp_path, [call("read_file", path="hello.py"), say("ok")])
    lines = tracer.path.read_text().splitlines()
    tracer.path.write_text("\n".join(lines[:3]) + '\n{"kind": "tool_ca')  # crash mid-write
    s = summarize(load(tracer.dir))
    assert s["stop_reason"] == "unfinished" and s["tool_calls"] == 1


def test_viewer_renders(ws, tmp_path):
    _, tracer, ev = traced_run(ws, tmp_path, [call("read_file", path="nope.py"), say("Gave up.")])
    text = render_run(ev)
    assert "✗ no such file" in text and "Gave up." in text and "[done] steps=2" in text
    assert tracer.run_id in render_list(tmp_path / "runs")


def test_fan_out_calls_every_listener():
    seen = []
    fan_out(lambda k, p: seen.append(("a", k)), None, lambda k, p: seen.append(("b", k)))("x", {})
    assert seen == [("a", "x"), ("b", "x")]


def test_cli_end_to_end_writes_trace(ws, tmp_path, monkeypatch, capsys):
    from agent import cli
    script = [call("read_file", path="hello.py"), say("It prints hi.")]
    monkeypatch.setattr(cli, "make_model", lambda provider, model: FakeModel(script))
    code = cli.main(["--workspace", str(ws.root), "--runs-dir", str(tmp_path / "runs"),
                     "what does hello.py print?"])
    out = capsys.readouterr().out
    assert code == 0 and "It prints hi." in out and "trace:" in out
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert summarize(load(run_dir))["stop_reason"] == "done"


def quota_429(quota_id, delay):
    import httpx
    return httpx.Response(429, json={"error": {"code": 429, "details": [
        {"violations": [{"quotaId": quota_id, "quotaValue": "20"}]},
        {"retryDelay": delay}]}}, request=httpx.Request("POST", "http://x"))


def test_daily_quota_fails_fast_with_its_own_stop_reason(monkeypatch, ws):
    import httpx
    from agent.llm import QuotaExhausted
    monkeypatch.setattr(httpx, "post", lambda *a, **k: quota_429(
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "58706s"))
    with pytest.raises(QuotaExhausted, match="PerDay.*16.3 h"):
        post_json("http://x", {}, {}, 1, sleep=lambda s: pytest.fail("must not wait"))

    class QuotaModel:
        def complete(self, *a):
            raise QuotaExhausted("out for today")
    r = run_agent(QuotaModel(), "t", default_tools(ws, allow_run=False))
    assert r.stop_reason == "quota"


def test_per_minute_quota_waits_as_long_as_asked_and_says_so(monkeypatch):
    import httpx
    replies = iter([quota_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "17s"),
                    httpx.Response(200, json={"ok": 1}, request=httpx.Request("POST", "http://x"))])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: next(replies))
    waits, said = [], []
    assert post_json("http://x", {}, {}, 1, sleep=waits.append, on_retry=said.append) == {"ok": 1}
    assert waits == [17.0] and "HTTP 429; retry 1/5 in 17s" in said[0]
