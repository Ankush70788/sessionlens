"""Step 4: the plumbing a team of agents needs (shared budget, rate limit, team traces, specs,
and the OpenAI-compatible provider used for a judge from another model family)."""
import json

import pytest

from agent import llm
from agent.agents import AgentSpec, run_spec
from agent.budget import Budget, BudgetExceeded, GovernedModel, RateLimiter
from agent.llm import (FakeModel, Message, ModelError, ToolCall, call, from_openai_response,
                       say, to_openai_messages)
from agent.loop import run_agent
from agent.tools import Tool, ToolSpec, Workspace, default_tools
from agent.trace import Tracer, load, summarize, tagged
from agent.view import render_run


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "a.txt").write_text("hi\n")
    return Workspace(root)


# ---- rate limiter ---------------------------------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_rate_limiter_waits_for_a_free_slot():
    clock = FakeClock()
    rl = RateLimiter(2, clock=clock, sleep=clock.sleep)
    assert rl.acquire() == 0 and rl.acquire() == 0
    clock.t = 10.0
    waited = rl.acquire()  # third call in the same minute: must wait until t=60
    assert 49.9 < waited < 50.2 and clock.t >= 60.0


def test_rate_limiter_off_when_rpm_is_none():
    rl = RateLimiter(None, sleep=lambda s: pytest.fail("should not sleep"))
    for _ in range(100):
        rl.acquire()


# ---- budget ---------------------------------------------------------------------------------

def test_budget_is_shared_and_billed_per_agent():
    budget = Budget(max_calls=3)
    inner = FakeModel([llm.ModelResponse("a", [], {"input_tokens": 5, "output_tokens": 1})] * 3)
    m = GovernedModel(inner, budget)
    coder, researcher = m.for_agent("coder#1"), m.for_agent("researcher#1")
    coder.complete("", [], [])
    researcher.complete("", [], [])
    researcher.complete("", [], [])
    with pytest.raises(BudgetExceeded):
        coder.complete("", [], [])
    snap = budget.snapshot()
    assert snap["calls"] == 3 and snap["tokens"] == 18
    assert snap["by_agent"] == {"coder#1": {"calls": 1, "tokens": 6},
                                "researcher#1": {"calls": 2, "tokens": 12}}


def test_budget_ends_loop_with_its_own_stop_reason(ws):
    m = GovernedModel(FakeModel([call("read_file", path="a.txt")] * 10), Budget(max_calls=2))
    r = run_agent(m, "t", default_tools(ws))
    assert r.stop_reason == "budget" and "2/2" in r.error


def test_budget_by_tokens():
    budget = Budget(max_tokens=10)
    m = GovernedModel(FakeModel([llm.ModelResponse("", [], {"input_tokens": 8,
                                                            "output_tokens": 4})] * 2), budget)
    m.complete("", [], [])
    with pytest.raises(BudgetExceeded):
        m.complete("", [], [])


# ---- team traces ----------------------------------------------------------------------------

def ask_tool(child: AgentSpec, on_event, parent: dict) -> Tool:
    """A minimal delegation tool, as the orchestrator will build in step 7."""
    def fn(args):
        _, res = run_spec(child, args["question"], on_event, parent_id=parent["id"])
        return res.final_text
    return Tool(ToolSpec("ask_helper", "Ask the helper agent.", {
        "type": "object", "properties": {"question": {"type": "string"}},
        "required": ["question"]}), fn)


def test_team_trace_tags_agents_and_stays_open_until_root_ends(ws, tmp_path):
    tracer = Tracer(tmp_path / "runs")
    helper = AgentSpec("helper", "help", FakeModel([say("42")]))
    parent: dict = {"id": "boss#1"}
    boss = AgentSpec("boss", "lead", FakeModel([call("ask_helper", question="answer?"),
                                                say("it is 42")]),
                     tools=[ask_tool(helper, tracer, parent)])
    _, r = run_spec(boss, "find the answer", tracer, agent_id="boss#1")
    assert r.final_text == "it is 42"
    tracer.close()

    events = load(tracer.dir)
    kinds = [(e["kind"], e["agent_id"]) for e in events]
    assert kinds[0] == ("run_start", "boss#1")
    assert kinds[-1] == ("run_end", "boss#1")  # written after the child's end: file stayed open
    child = [e for e in events if e["agent_id"].startswith("helper#")]
    assert {e["parent_id"] for e in child} == {"boss#1"}
    assert {e["role"] for e in child} == {"helper"}

    s = summarize(events)
    assert s["task"] == "find the answer" and s["stop_reason"] == "done"
    assert s["by_agent"]["boss#1"]["model_calls"] == 2
    assert sum(a["model_calls"] for a in s["by_agent"].values()) == 3
    text = render_run(events)
    assert "starts (asked by boss#1)" in text and "[boss#1]" in text


def test_tagged_keeps_payload_and_tolerates_no_listener():
    got = []
    tagged(lambda k, p: got.append((k, p)), "x#1", "y#1")("tool_call", {"name": "n"})
    assert got == [("tool_call", {"agent_id": "x#1", "parent_id": "y#1", "role": "x",
                                  "name": "n"})]
    tagged(None, "x#1")("run_start", {})


def test_run_spec_gives_each_run_its_own_id():
    spec = AgentSpec("solo", "", FakeModel([say("a"), say("b")]))
    a, _ = run_spec(spec, "t")
    b, _ = run_spec(spec, "t")
    assert a != b and a.startswith("solo#") and b.startswith("solo#")


def test_run_spec_bills_the_running_agent():
    budget = Budget()
    spec = AgentSpec("w", "", GovernedModel(FakeModel([say("x")]), budget))
    aid, _ = run_spec(spec, "t")
    assert list(budget.snapshot()["by_agent"]) == [aid]


# ---- OpenAI-compatible provider ---------------------------------------------------------------

def test_openai_translation_round_trip():
    msgs = [Message("user", "hi"),
            Message("assistant", "", tool_calls=[ToolCall("c1", "read_file", {"path": "a"})]),
            Message("tool", "boom", tool_call_id="c1", tool_name="read_file", is_error=True)]
    out = to_openai_messages("sys", msgs)
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[2]["content"] is None
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"path": "a"}
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "ERROR: boom"}


def test_openai_response_parsing_and_broken_json():
    r = from_openai_response({"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "x", "function": {"name": "f", "arguments": '{"a": 1}'}},
        {"id": "y", "function": {"name": "g", "arguments": '{"a": '}}]}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    assert r.text == "" and r.tool_calls[0].args == {"a": 1}
    assert r.tool_calls[1].args == {"_invalid_json": '{"a": '}
    assert r.usage == {"input_tokens": 3, "output_tokens": 2}
    with pytest.raises(ModelError):
        from_openai_response({"choices": []})


def test_openai_compat_needs_a_named_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    with pytest.raises(ModelError, match="GROQ_MODEL"):
        llm.make_model("groq")
    monkeypatch.setenv("GROQ_MODEL", "some-model")
    m = llm.make_model("groq")
    assert m.model == "some-model" and m.base.startswith("https://api.groq.com")


def test_openai_compat_sends_bearer_and_tools(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret")
    sent = {}

    def fake_post(url, body, headers, timeout):
        sent.update(url=url, body=body, headers=headers)
        return {"choices": [{"message": {"content": "ok"}}]}
    monkeypatch.setattr(llm, "post_json", fake_post)
    m = llm.make_model("openrouter", "m1")
    r = m.complete("s", [Message("user", "hi")], [ToolSpec("t", "d", {"type": "object"})])
    assert r.text == "ok"
    assert sent["url"].endswith("/chat/completions")
    assert sent["headers"] == {"Authorization": "Bearer secret"}
    assert sent["body"]["tools"][0]["function"]["name"] == "t"


def test_list_gemini_models_filters_generate_content(monkeypatch):
    class R:
        status_code = 200

        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data
    pages = [R({"models": [{"name": "models/a", "supportedGenerationMethods": ["generateContent"]},
                           {"name": "models/emb", "supportedGenerationMethods": ["embedContent"]}],
                "nextPageToken": "p2"}),
             R({"models": [{"name": "models/b", "supportedGenerationMethods": ["generateContent"]}]})]
    monkeypatch.setattr(llm.httpx, "get", lambda *a, **k: pages.pop(0))
    names = [m["name"] for m in llm.list_gemini_models("k")]
    assert names == ["models/a", "models/b"]


def test_dotenv_skips_empty_values_and_inline_comments(tmp_path, monkeypatch):
    from agent.cli import load_dotenv
    for k in ("DOT_EMPTY", "DOT_SET", "DOT_COMMENT"):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("DOT_EMPTY=\nDOT_SET='abc'\nDOT_COMMENT=8   # requests/minute\n# x=y\n")
    load_dotenv(env)
    import os
    assert "DOT_EMPTY" not in os.environ
    assert os.environ["DOT_SET"] == "abc" and os.environ["DOT_COMMENT"] == "8"
