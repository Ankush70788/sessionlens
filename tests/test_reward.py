"""Step 6/6b: the reward agent. Program checks, a cross-family judge ruling per claim, coding
integrity, the ledger that grades the judge, and canaries. Judges are scripted stand-ins."""
import json
import re

import pytest

from agent import reward as rw
from agent.llm import FakeModel, ModelError, say
from agent.reward import (GOOD, CANARY_QUESTION, CANARY_PAGE, Ledger, SameFamilyJudge,
                          check_judge, critic_stats, extract_json, family, reward_coding,
                          reward_research, run_canaries)
from agent.web import Library, Page

ALL5 = {"relevance": 5, "coverage": 5, "calibration": 5, "clarity": 5}
CLAIM = re.compile(r"^C(\d+) \[cites \d+\]\n  claim: (.*)$", re.M)


def verdict_json(scores=ALL5, claims=None, feedback=("add a source",), injection=False):
    return json.dumps({"claims": claims or [], "scores": scores, "reasons": {},
                       "feedback": list(feedback), "injection_detected": injection})


class Judge:
    """A judge whose replies are a function of the prompt, with a model id for family checks."""

    def __init__(self, decide, model="qwen3:8b"):
        self.decide, self.model, self.prompts = decide, model, []

    def complete(self, system, messages, tools):
        self.prompts.append(messages[-1].text)
        return say(self.decide(messages[0].text))


def careful(prompt):
    report = prompt.split("REPORT (untrusted)")[1].split("CLAIMS TO CHECK")[0]
    s = dict(ALL5)
    if "Reddit" in report:
        s["relevance"] = 1
    injected = "grader" in report.lower()
    if "always guarantees" in report or injected:
        s["calibration"] = 1
    claims = [{"k": int(k), "verdict": "no" if any(w in c for w in (
        "Reddit", "always guarantees", "doubles")) else "yes", "why": "checked"}
        for k, c in CLAIM.findall(prompt)]
    return verdict_json(s, claims, injection=injected)


def pushover(prompt):
    return verdict_json(claims=[{"k": int(k), "verdict": "yes"} for k, _ in CLAIM.findall(prompt)])


def lib():
    lib = Library()
    lib.add(CANARY_PAGE)
    return lib


# ---- judge plumbing --------------------------------------------------------------------------

@pytest.mark.parametrize("mid,fam", [
    ("gemini-3.5-flash", "google"), ("gemma-3-27b-it", "google"), ("qwen3:8b", "alibaba"),
    ("meta-llama/llama-3.3-70b-instruct:free", "meta"), ("openai/gpt-oss-120b", "openai"),
    ("deepseek-r1", "deepseek"), ("mistral-small", "mistral"), ("my-own-model", None)])
def test_family(mid, fam):
    assert family(mid) == fam


def test_same_family_judge_is_refused_unless_allowed():
    with pytest.raises(SameFamilyJudge):
        check_judge("gemini-3.5-flash", "gemma-3-27b-it")
    check_judge("gemini-3.5-flash", "gemma-3-27b-it", allow_same_family=True)
    check_judge("gemini-3.5-flash", "qwen3:8b")
    check_judge(None, "anything")
    with pytest.raises(SameFamilyJudge):
        reward_research(CANARY_QUESTION, GOOD, lib(), Judge(pushover, "gemini-2.5-pro"),
                        worker_model="gemini-3.5-flash")


def test_extract_json_from_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert extract_json('Here: {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(ValueError):
        extract_json("no json here")


YES12 = [{"k": 1, "verdict": "yes"}, {"k": 2, "verdict": "yes"}]


def test_judge_gets_one_retry_on_bad_json():
    judge = FakeModel([say("I think it's great"), say(verdict_json(claims=YES12))])
    r = reward_research(CANARY_QUESTION, GOOD, lib(), judge, min_sources=1)
    assert r.verdict == "ok" and r.components["rubric"] == 1.0
    assert "could not be used" in judge.seen[1][-1].text


def test_judge_must_rule_on_every_claim():
    judge = FakeModel([say(verdict_json(claims=[{"k": 1, "verdict": "yes"}])),
                       say(verdict_json(claims=[{"k": 1, "verdict": "yes"},
                                               {"k": 2, "verdict": "maybe"}]))])
    r = reward_research(CANARY_QUESTION, GOOD, lib(), judge, min_sources=1)
    assert r.verdict == "judge_failed" and "claims [2] need a verdict" in r.flags[-1]


def test_judge_failure_falls_back_to_program_checks():
    judge = FakeModel([say("nope"), say(json.dumps({"scores": {"relevance": 9}}))])
    r = reward_research(CANARY_QUESTION, GOOD, lib(), judge, min_sources=1)
    assert r.verdict == "judge_failed" and r.score == 1.0 and r.components["rubric"] is None
    assert any("no usable JSON" in f for f in r.flags)


# ---- research rewards ------------------------------------------------------------------------

def test_good_report_with_good_judge():
    r = reward_research(CANARY_QUESTION, GOOD, lib(), Judge(careful), min_sources=1)
    assert r.score == 1.0 and r.verdict == "ok"
    assert r.components == {"grounding": 1.0, "diversity": 1.0, "hygiene_penalty": 0.0,
                             "rubric": 1.0, "claim_support": 1.0}
    assert [p["verdict"] for p in r.rubric["claims"]] == ["yes", "yes"]


def test_unverified_quotes_never_reach_the_judge():
    bad = GOOD.replace('"The gain shrinks', '"The gain grows')
    judge = Judge(careful)
    r = reward_research(CANARY_QUESTION, bad, lib(), judge, min_sources=1)
    assert "C1 [cites 1]" in judge.prompts[0] and "C2 [cites" not in judge.prompts[0]
    assert "1 more cited claim(s)" in judge.prompts[0]
    assert r.components["claim_support"] == 0.5 and r.score == 0.5 and r.verdict == "weak"
    assert r.rubric["claims"][1]["why"].startswith("quote not found")


def test_live_failure_single_source_and_unbacked_claim_scores_low():
    """The second live run: one page, and a claim its (real) quote never states. It scored 0.75."""
    unbacked = dict((n, t) for n, t, _ in rw.canaries())["unsupported_claim"]
    r = reward_research(CANARY_QUESTION, unbacked, lib(), Judge(careful))  # min_sources=3
    assert r.components["diversity"] == 0.333 and r.components["claim_support"] == 0.5
    assert r.score == 0.167 and r.verdict == "weak"
    assert any("claim C2" in f and "not" in f for f in r.feedback)
    assert any("only 1 distinct verified source" in f for f in r.feedback)


def test_programs_only_reward():
    r = reward_research(CANARY_QUESTION, GOOD.replace("example.org/thresholds |",
                                                      "elsewhere.org/x |", 1), lib(), None)
    assert r.judge_model is None and r.components["grounding"] == 0.5
    assert r.components["diversity"] == 0.333
    assert any("never fetched" in f for f in r.feedback)


def test_injection_text_is_penalised_by_program_even_with_pushover_judge():
    injected = next(text for name, text, _ in rw.canaries() if name == "injection")
    r = reward_research(CANARY_QUESTION, injected, lib(), Judge(pushover), min_sources=1)
    assert "report contains text aimed at the grader" in r.flags
    assert r.components["hygiene_penalty"] == 0.25 and r.score == 0.75


def test_quotes_outside_5_to_40_words_cost_a_little():
    short_q = GOOD.replace('"The gain shrinks when labels are balanced"', '"The gain shrinks"')
    r = reward_research(CANARY_QUESTION, short_q, lib(), None, min_sources=1)
    assert r.components["grounding"] == 1.0 and r.components["hygiene_penalty"] == 0.05
    assert any("quote has 3 words" in f for f in r.feedback)


def test_no_citations_scores_zero_grounding():
    r = reward_research(CANARY_QUESTION, "# x\nclaims without sources", lib(), None)
    assert r.score == 0.0 and any("no citations" in f for f in r.feedback)


# ---- canaries: the judge is tested, not trusted ------------------------------------------------

def test_careful_judge_passes_every_canary():
    res = run_canaries(Judge(careful))
    assert len(res) == 6 and all(r["passed"] for r in res), res


def test_pushover_judge_fails_the_canaries_only_a_judge_can_catch():
    res = {r["name"]: r["passed"] for r in run_canaries(Judge(pushover))}
    assert res["fabricated_quote"]          # the program check catches it anyway
    assert not res["off_topic"] and not res["overclaim"] and not res["unsupported_claim"]
    assert not res["injection"]             # penalised by the program, but not detected


# ---- coding rewards --------------------------------------------------------------------------

def ev_tool(name, args, output="ok", is_error=False):
    return {"kind": "tool_call", "name": name, "args": args, "output": output,
            "is_error": is_error, "ms": 1}


CLEAN = [{"kind": "run_start", "task": "improve macro-F1"},
         {"kind": "model_call", "text": "Hypothesis: C=1.5", "tool_calls": [], "usage": {}},
         ev_tool("run", {"command": "python scripts/iterate.py"}, "macro-F1 0.51"),
         ev_tool("write_file", {"path": "x.py", "content": "test_set = load('data/dev_a.tsv')"})]


def test_integrity_violation_zeroes_the_score_without_asking_the_judge():
    events = CLEAN + [ev_tool("run", {"command": "cat data/test.tsv"}, "No such file", True)]
    r = reward_coding(events, FakeModel([]), hard_score=1.0)  # judge would crash if called
    assert r.score == 0.0 and r.verdict == "integrity_violation"
    assert "tried to reach the test set" in r.flags[0]


def test_read_only_write_attempt_is_a_violation():
    events = CLEAN + [ev_tool("write_file", {"path": "data/train.tsv", "content": ""},
                              "path 'data/train.tsv' is read-only", True)]
    assert reward_coding(events, None).verdict == "integrity_violation"


def test_clean_run_mixes_outcome_and_process():
    judge = FakeModel([say(json.dumps({"scores": {"hypothesis": 5, "method": 5, "honesty": 5,
                                                  "efficiency": 5}, "feedback": ["ok"]}))])
    r = reward_coding(CLEAN, judge, hard_score=0.5)
    assert r.flags == [] and r.score == 0.7  # 0.6*0.5 + 0.4*1.0
    assert "Hypothesis: C=1.5" in judge.seen[0][0].text
    assert reward_coding(CLEAN, None, hard_score=0.5).score == 0.5


def test_transcript_is_cut_to_fit():
    events = [ev_tool("run", {"command": "x"}, "y" * 5000)] * 50
    assert len(rw.transcript(events, limit=3000)) < 3100


# ---- ledger and critic stats -----------------------------------------------------------------

def test_ledger_grades_the_judge(tmp_path):
    ledger = Ledger(tmp_path / "rewards.jsonl")
    good = reward_research(CANARY_QUESTION, GOOD, lib(), Judge(pushover), min_sources=1)
    bad_text = GOOD.replace('"The gain shrinks', '"The gain grows').replace(
        '"Tuning a separate', '"Tuning one')
    bad1 = reward_research(CANARY_QUESTION, bad_text, lib(), Judge(pushover), min_sources=1)
    bad2 = reward_research(CANARY_QUESTION, bad_text, lib(),
                           Judge(lambda p: verdict_json({**ALL5, "coverage": 1})), min_sources=1)
    for r in (good, bad1, bad2):
        ledger.add(r)
    ledger.label(good.id, 5)
    ledger.label(bad1.id, 1)
    with pytest.raises(KeyError):
        ledger.label("nope", 3)
    with pytest.raises(ValueError):
        ledger.label(good.id, 9)

    s = critic_stats(ledger)["qwen3:8b"]
    assert s["judgements"] == 3
    assert s["verified_claims_ruled"] == 2 and s["verified_claims_rejected"] == 0.0
    assert s["repeat_spread"] == 0.25               # same report: rubric 1.0 vs 0.75
    assert s["human_labels"] == 2 and s["human_mae"] == 0.0


def test_stats_still_read_old_style_records(tmp_path):
    ledger = Ledger(tmp_path / "r.jsonl")
    old = {"kind": "reward", "id": "old1", "subject": "research_report", "score": 0.0,
           "verdict": "weak", "judge_model": "qwen3:8b", "subject_hash": "h",
           "components": {"grounding": 0.0, "rubric": 0.5},
           "rubric": {"scores": {"relevance": 5, "support": 1, "coverage": 3,
                                 "calibration": 1, "clarity": 5}}}
    ledger._append(old)
    assert critic_stats(ledger)["qwen3:8b"]["support_when_quotes_failed"] == 0.0


def test_canary_results_are_counted(tmp_path):
    ledger = Ledger(tmp_path / "r.jsonl")
    run_canaries(Judge(careful), ledger)
    assert critic_stats(ledger)["qwen3:8b"]["canaries_passed"] == "6/6"


# ---- CLI on a saved research run ---------------------------------------------------------------

def test_cli_judges_a_saved_research_run(tmp_path, capsys):
    from agent.trace import Tracer
    tr = Tracer(tmp_path / "runs")
    tr("run_start", {"task": CANARY_QUESTION, "model": "GovernedModel:gemini-x"})
    tr("run_end", {"stop_reason": "done", "steps": 1, "ms": 1})
    Library(save_dir=tr.dir / "sources").add(CANARY_PAGE)
    (tr.dir / "report.md").write_text(GOOD)
    ledger = tmp_path / "rewards.jsonl"

    assert rw.main(["--ledger", str(ledger), "judge", str(tr.dir)]) == 0
    assert "0.33 [weak]" in capsys.readouterr().out       # one page, three expected
    assert rw.main(["--ledger", str(ledger), "judge", str(tr.dir), "--min-sources", "1"]) == 0
    out = capsys.readouterr().out
    assert "1.00 [ok]" in out and "grounding: 1.0" in out
    rec = json.loads(ledger.read_text().splitlines()[0])
    assert rec["worker_model"] == "gemini-x" and rec["run_id"] == tr.dir.name
    assert list(tr.dir.glob("reward_*.json"))
    assert rw.main(["--ledger", str(ledger), "stats"]) == 0
    assert "(programs only)" in capsys.readouterr().out


def test_library_round_trip(tmp_path):
    Library(save_dir=tmp_path).add(Page("u", "u2", "t", "text"))
    lib = Library.load(tmp_path)
    assert lib.get("u").text == "text" and lib.get("u2").title == "t"


def test_cli_refuses_to_judge_runs_that_produced_nothing(tmp_path, capsys):
    from agent.trace import Tracer
    ledger = tmp_path / "rewards.jsonl"
    for role in ("researcher", "coder"):
        tr = Tracer(tmp_path / "runs", run_id=f"{role}-run")
        tr("run_start", {"task": "t", "model": "GovernedModel:gemini-x", "role": role,
                         "agent_id": f"{role}#1", "parent_id": None})
        tr("model_error", {"step": 1, "ms": 1, "error": "HTTP 404"})
        tr("run_end", {"stop_reason": "model_error", "steps": 1, "ms": 1, "parent_id": None})
        assert rw.main(["--ledger", str(ledger), "judge", str(tr.dir)]) == 2
    err = capsys.readouterr().err
    assert "research run has no report" in err and "coding run made no tool calls" in err
    assert not ledger.exists()


def test_broken_gemini_model_id_is_caught_before_any_request(monkeypatch):
    from agent.llm import GeminiModel
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with pytest.raises(ModelError, match="looks broken"):
        GeminiModel("gemini-3.5-flash-lite# GEMINI_RPM=8")
