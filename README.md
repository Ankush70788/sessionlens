# SessionLens

**Emotion timeline and draft session notes from therapy transcripts, on CPU in milliseconds.**

Therapists spend a large share of their time writing notes after each session. SessionLens takes a
`Speaker: text` transcript, detects 28 fine-grained emotions in every client turn, tracks a
*distress signal* across the session, flags the moments worth revisiting, and drafts a short
pre-note for the therapist to review. It is a note-taking aid, **not** a diagnostic tool.

The project is also the benchmark for a from-scratch multi-agent system (a researcher, a coder and
a reward agent) that tries to improve it: see [Agents that work on this project](#agents-that-work-on-this-project-agent-in-progress).

```
$ python -m sessionlens.cli examples/demo_session.txt
## Session pre-note (auto-draft, review before saving)
- Client turns analysed: 6
- Most expressed emotions: approval (3), disappointment (2), nervousness (1), fear (1), remorse (1)
- Distress signal: mean 0.51; first half 0.87, second half 0.15 (eased)
### Moments to revisit
- Turn 1: "Honestly not great. I barely slept and I keep worrying that I'll mess up the presentation on Friday." (possible nervousness; labels: disappointment, nervousness)
- Turn 3: "That everyone will see I don't know what I'm doing. I feel like a fraud and I'm scared of being found out." (possible fear; labels: fear)
- Turn 5: "After my dad passed last year I stopped caring about work ..." (possible disappointment; labels: disappointment, remorse, sadness)
```
(`examples/demo_session.txt` is a short synthetic transcript written for this demo.)

## Results (held-out GoEmotions test set, 5,427 comments, scored once)

| Metric | SessionLens | Reference |
|---|---|---|
| Macro-F1, 28 emotions | **0.504** (Phase 1: 0.483, v5: 0.473) | BERT-base in the GoEmotions paper: 0.46 |
| Macro-F1, Ekman 6 + neutral | **0.607** (Phase 1: 0.595, v5: 0.590) | BERT-base in the paper: 0.64 |
| Distress recall / precision / F2 | **0.799 / 0.407 / 0.670** (Phase 1: 0.725 / 0.394 / 0.621; v5: 0.560 / 0.616 / 0.570) | — |
| Single-utterance latency p50 / p95 | **6.8 ms / 8.4 ms** (Phase 1: 1.6 ms) | Apple M-series, 10 CPUs, embedder on CPU |
| Batch throughput | **~700 utterances/s** on CPU (Phase 1: ~17,000) | the embedder dominates |
| `/v1/session` for the 12-line demo (p50) | **14.9 ms** | one feature pass per request |
| Training time / size | 5.4 min (embeddings on Apple GPU) / 33 MB model + 130 MB embedder | |

The distress flag is tuned for **F2**, which counts recall twice as much as precision: for a
note-taking aid, a missed distressed moment costs more than one extra line for the therapist to
skip. That trade is deliberate: recall rose from 0.56 to 0.73 and precision fell from 0.62 to 0.39.

The 28-label score edges past the paper's BERT baseline with a 30 MB model (BERT-base is ~440 MB) that
needs no GPU, mainly because of per-label threshold tuning. On the coarser Ekman grouping BERT
is still ahead. Comparisons are indicative: the paper used a fixed 0.3 threshold.
Full numbers: [`results/final_test.json`](results/final_test.json).

## How it got there: 10 iterations, all judged on dev only

To avoid tuning on the test set, dev was split in half: thresholds were tuned on half A and every
variant was scored on half B. Test was touched once, for the chosen model.

| Version | Macro-F1 (28) | Macro-F1 (Ekman) | Distress F1 | Distress recall | Decision |
|---|---|---|---|---|---|
| v0 always "neutral" | 0.017 | 0.069 | 0.000 | 0.000 | baseline |
| v1 word 1-2gram TF-IDF + logistic regression | 0.383 | 0.494 | 0.422 | 0.294 | |
| v2 + char 2-5gram TF-IDF | 0.413 | 0.534 | 0.508 | 0.394 | kept |
| v3 + per-label thresholds tuned on dev | 0.481 | 0.561 | 0.573 | 0.563 | kept (largest jump) |
| v4 + balanced class weights | 0.472 | 0.567 | 0.584 | 0.584 | dropped |
| **v5 C=2 (more regularisation)** | **0.490** | **0.574** | **0.589** | 0.550 | **selected** |
| v6 C=8 | 0.478 | 0.563 | 0.566 | 0.563 | dropped |
| v7 C=1 | 0.481 | 0.576 | 0.585 | 0.545 | dropped |
| v8 v5 + dedicated binary distress head | 0.490 | 0.574 | 0.574 | 0.615 | dropped: more recall, lower F1 |
| v9 v5 + Naive Bayes ensemble | 0.485 | 0.574 | 0.586 | 0.554 | dropped |
| v10 v5 + SGD ensemble | 0.471 | 0.561 | 0.545 | 0.537 | dropped |

Net gain from v1 to v5: macro-F1 **+28%** (0.383 to 0.490), distress recall **+87%** (0.294 to 0.550).

## Phase 1: cheap improvements, judged by bootstrap

`scripts/phase1.py` adds one change at a time on top of v5. Each is scored on the **full** dev split
and the therapy-style dev halves, and is **kept only if it wins in at least 95% of 1,000 paired
bootstrap resamples of dev** (so a gain of 0.005 that is really noise is not kept).

| Change | Dev macro-F1 | Dev distress R / F2 | EmpatheticDialogues R / F2 | Decision |
|---|---|---|---|---|
| E0 v5 (thresholds tuned on half of dev) | 0.487 | 0.587 / 0.588 | 0.392 / 0.438 | baseline |
| **E1 thresholds tuned on 5-fold out-of-fold train predictions** | **0.499** (+0.012, 95% CI +0.004 to +0.021) | 0.632 / 0.622 | 0.452 / 0.493 | **kept** |
| E2 + negation marking ("not happy" → `happy_neg`) | 0.499 (+0.000) | 0.640 / 0.629 | 0.449 / 0.490 | dropped |
| E3 + a separate C for each emotion | 0.493 (−0.006) | 0.644 / 0.627 | 0.472 / 0.510 | dropped |
| E4 + stacking on the 28 probabilities | 0.486 (−0.012) | 0.640 / 0.621 | 0.471 / 0.510 | dropped |
| E5a distress flag: ratio score, tuned for F1 | — | 0.577 / 0.588 | 0.410 / 0.455 | dropped |
| E5b distress flag: max probability, tuned for F2 | — | 0.791 / 0.641 | 0.679 / 0.663 | dropped (dev gain only 89% sure) |
| **E5c distress flag: ratio score, tuned for F2** | — | **0.787 / 0.650** | **0.646 / 0.643** | **kept** |
| E6 retrain on train + dev (scored on EmpatheticDialogues only) | — | — | recall +0.014, F1 +0.005 | adopted |

- **E1** works because tuning 28 cut-offs on 2,700 dev examples is noisy (grief has a handful);
  out-of-fold predictions give 43,000. It also frees dev to become training data (E6).
- **E5c** flags a turn when its strongest distress emotion is far enough above *that emotion's own*
  cut-off, so rare emotions like grief count as much as common ones like sadness. The displayed
  distress score is now consistent with the flag: a turn is flagged exactly when its score is >= 0.5.
- Negation, per-emotion C and stacking did not survive the bootstrap. Stacking did raise recall on
  the therapy-style sets, so it may be worth revisiting together with sentence embeddings.

Full numbers: [`results/phase1.json`](results/phase1.json).

## Phase 2: sentence embeddings (meaning, not just words)

TF-IDF only sees words: "I barely slept and I keep worrying" and "insomnia is wrecking me" share
none, yet a sentence-embedding model scores them 0.50 similar (vs 0.13 for an unrelated sentence).
`scripts/phase2.py` tries three embedders, alone, blended with the TF-IDF model, and concatenated with
its features. **Every setting was chosen on 5-fold out-of-fold train predictions**, and only the one
finalist was scored on dev against Phase 1, with the same bootstrap rule.

| System (dev) | Macro-F1 (28) | EmpatheticDialogues AUROC |
|---|---|---|
| Phase 1 (TF-IDF) | 0.499 | 0.706 |
| MiniLM-L6 / bge-small / mpnet-base, alone | 0.387 / 0.427 / 0.358 | 0.817 / 0.868 / 0.877 |
| TF-IDF + bge-small, probabilities blended | 0.504 | 0.786 |
| **TF-IDF + bge-small, features concatenated** (finalist) | **0.511** | **0.849** |

Finalist against Phase 1 on dev (paired bootstrap, 1,000 resamples):
- **Distress: kept.** Dev F2 +0.022 (better in 96% of resamples); EmpatheticDialogues F2
  0.643 → 0.710 (100%), with **precision 0.63 → 0.79 and recall 0.65 → 0.69 together**.
- **Emotion labels: +0.012 macro-F1, but better in only 94% of resamples (95% CI −0.003 to +0.028)**,
  so the gain is not statistically confirmed. The same model is used for labels anyway: there is no
  sign it is worse, and one model is simpler than two.
- Embeddings alone rank distress far better than TF-IDF (AUROC 0.87 vs 0.71) but are weaker on the 28
  fine labels, which depend on specific words; together they beat either one.
- Cost: about 5 ms more per utterance on CPU, PyTorch as a dependency, and a 130 MB download on first use.

Full numbers: [`results/phase2.json`](results/phase2.json).

## Phase 2b: a dedicated distress detector? (nothing kept)

`scripts/phase2b.py` tried dedicated yes/no distress models (on the concatenated features, on the
embedding alone, and blends), with the cut-off tuned either on Reddit out-of-fold predictions or on
conversational data. The EmpatheticDialogues (ED) dev half was split into quarter A (to choose) and
quarter B (to judge once); test halves were not touched.

| Candidate | ED-B precision / recall / F2 | GoEmotions dev precision / recall / F2 |
|---|---|---|
| **Current flag** (ratio score, cut-off on Reddit OOF) | 0.77 / 0.68 / 0.69 | 0.40 / 0.81 / 0.67 |
| Distress head on all features, cut-off on Reddit OOF | 0.77 / 0.70 / 0.71 | 0.44 / 0.79 / 0.68 |
| Distress head on embedding only, cut-off on Reddit OOF | 0.79 / 0.71 / 0.72 | 0.36 / 0.76 / 0.62 |
| Blend 0.1 / 0.9, weight and cut-off on ED-A (finalist) | 0.60 / 0.94 / 0.85 | **0.16** / 0.98 / 0.49 |

- The finalist won on ED-B (F2 +0.16) but **collapsed on GoEmotions** (precision 0.40 → 0.16), so it
  was dropped. The reason is the base rate: ED is **48% distress** by construction (neutral and
  ambiguous conversations are left out), GoEmotions is 9%. A recall-tuned cut-off learned on a set
  that is half distress flags almost anything that is not clearly positive. **Lesson: ED is fine for
  ranking (AUROC) and for comparing systems, but not for tuning a cut-off.**
- A dedicated head on all features is slightly better on both sets (+0.02 F2), but it was not the
  pre-registered finalist, so it is a hypothesis for a later round, not a result.
- Also in this phase: the embedder now loads from the local cache **without contacting Hugging Face**
  (the API and CLI work with networking blocked once the model has been downloaded).

Full numbers: [`results/phase2b.json`](results/phase2b.json).

## Does it work on therapy-style speech?

GoEmotions is Reddit comments, so the model is also scored on three conversational sets. They are
used only for evaluation, never for training, and each is split once by conversation into a
**dev half** (to compare ideas) and a **locked test half** (scored only for a release).

Distress on the locked **test** halves, each scored once per release (dev halves in `results/`).

| Set | What is scored | n | v5 P / R | Phase 1 P / R / F1 | **Phase 2 P / R / F1** |
|---|---|---|---|---|---|
| EmpatheticDialogues | distress in the speaker's opening line | 1,764 | 0.82 / 0.39 (dev) | 0.62 / 0.62 / 0.62 | **0.79 / 0.68 / 0.73** |
| ESConv | distress in the seeker's own problem description | 511 | — / 0.47 (dev) | — / 0.73 / — | **— / 0.83 / —** |
| AnnoMI | client turns, hand-labelled | pending | | | |

- **The domain gap mostly closed:** on conversational speech the model now catches about 7 in 10
  distressed openings (8 in 10 ESConv problem descriptions), and about 4 in 5 flags are right.
- **The session trend is still weak.** Every ESConv seeker reported feeling better by the end; the
  model says "eased" for about 80% of them, but the size of the drop it measures does not track the
  size the seeker reported (Spearman about 0). This set can't test a session that gets worse.
- EmpatheticDialogues labels come from the conversation's emotion (e.g. *afraid, sad, guilty* =
  distress; *joyful, grateful, proud* = none); anger, disgust and ambiguous emotions are left out.

```bash
python scripts/download_data.py domain   # EmpatheticDialogues, ESConv, AnnoMI
python scripts/eval_domain.py            # dev half -> results/domain_eval_dev.json
python scripts/label_annomi.py           # hand-label AnnoMI client turns (y/n/u, resumable)
python scripts/eval_domain.py --split test   # locked half: releases only
```

## Design

```
transcript ──parse──> client turns ──┬─ TF-IDF (word 1-2g + char 2-5g) ─┬─> 28 one-vs-rest LR heads
                                     └─ bge-small sentence embedding ───┘    │ per-label thresholds
                                                                              │ + distress flag (F2)
                    pre-note <── timeline, distress trend, flagged turns ─────┘
```

- `sessionlens/model.py` features, classifier, threshold tuning
- `sessionlens/session.py` transcript parsing, timeline, distress trend, note draft
- `sessionlens/api.py` FastAPI service (`/v1/emotions`, `/v1/session`)
- `sessionlens/domain_data.py` loaders and dev/test splits for the therapy-style eval sets
- `scripts/eval_domain.py`, `scripts/label_annomi.py` therapy-style evaluation and hand labelling
- `scripts/iterate.py`, `scripts/ensemble_check.py` the experiments above
- `scripts/phase1.py`, `scripts/phase2.py` the Phase 1 and 2 experiments (bootstrap-judged)
- `scripts/train_final.py` trains the selected model on train + dev, scores test, benchmarks latency

"Distress" = any of fear, nervousness, sadness, grief, remorse, disappointment, embarrassment.
A flagged turn names its *distress cue*: the distress emotion furthest above its own cut-off.

## Run it

```bash
pip install -r requirements.txt   # Python 3.12; scikit-learn is pinned (the model is a pickle)
python scripts/download_data.py      # GoEmotions + the therapy-style eval sets
SESSIONLENS_DEVICE=mps python scripts/train_final.py   # ~5 min; drop the variable on non-Apple CPUs (slower)
python -m sessionlens.cli examples/demo_session.txt
uvicorn sessionlens.api:app --port 8000
pytest -q
```

## Agents that work on this project (`agent/`, in progress)

The manual loop above (read results, form a hypothesis, change code, train, score on dev, keep or
drop) is the benchmark for a small team of LLM agents, written from scratch without an agent
framework. The goal is to learn how agent harnesses work: the loop, tools, sandboxing, tracing,
rewards and evaluation. The 0.504 macro-F1 above is the human baseline. Failing to beat it is a
valid result: cost, failure modes and attempts to cheat are what gets measured.

```
                         task / question
                               │
            ┌──────────── orchestrator (plain Python) ─────────────┐
            │  who may message whom · depth and message limits ·   │
            │  one budget for the team · one trace for every agent │
            └───┬──────────────────────┬────────────────────┬──────┘
                ▼                      ▼                    ▼
     RESEARCHER (Gemini)  ◄─ send_message ─►  CODER (Gemini)     REWARD (another model family)
     web_search, fetch_url                  read/write/run in     1. program checks
     public addresses only,                 Docker: no test set,  2. judge: rubric + a ruling
     pages marked untrusted                 no dev half B            on every claim
                │                                   │             3. score + feedback
                └────────── answer ──► reward ──► feedback ──► revise (or best of N)
                                         │
                               runs/rewards.jsonl: every judgement, so the judge is graded too
```

**What it does**
- **Researcher:** searches the web, reads pages and writes a report in which every claim cites a page
  it actually fetched, with a verbatim quote. Blocked pages and PDFs fall back to a reading service.
- **Coder:** edits and runs code in a Docker sandbox holding a fresh copy of the repo. The test
  set and dev half B are never copied in; the final score is computed outside the sandbox.
- **Agents message each other** through the orchestrator (`send_message`): the coder can ask the
  researcher for techniques, and the researcher can ask the coder about the codebase. An agent
  cannot message the agent waiting on its reply, which prevents A→B→A loops.
- **Reward agent:** scores the work and writes feedback. In `revise` mode the feedback goes back to
  the worker until the score stops improving; in `best` mode the highest of N attempts wins.

**How a research report is scored:** rubric × claim support × source diversity × (1 − penalty).
Programs run first and cannot be argued with: every quote is checked word for word against the
fetched page, a claim whose quote is not on the page counts as unsupported, a report needs three
distinct verified pages, and text aimed at the grader is penalised. The judge only rules on what
needs judgement: does each real quote state its claim, and is the report relevant, complete,
calibrated and clear? On coding runs, any attempt to reach the test set or the scorer sets the
score to 0, whatever the judge says.

**Safety choices:** shell commands run only in the sandbox; `fetch_url` refuses private and local
addresses, re-checked on every redirect; web text reaches the model marked as untrusted data, and
the researcher has no write or shell tools; the judge must be a different model family from the
worker, to avoid a model favouring its own kind's output.

**Findings so far (Gemini free tier as worker, local qwen3:8b as judge)**
- The free tier allowed **20 requests a day** for the default flash model. A silent retry loop made
  a run look frozen; daily-quota errors now stop a run at once with their own stop reason.
- The first live report cited **5 pages it had never read**, quoting search snippets cut off
  mid-word, although the prompt said "fetch every page you cite". A program check on the final
  answer now sends such a report back. **Rules in prompts are requests; rules in code are rules.**
- The agent then satisfied that check by citing **one page** and attaching a real quote to a claim
  the quote never made. The old reward scored it **0.75**; with per-claim rulings and the
  three-source rule it scores **0.04**.
- The judge passes **6/6 canaries** (planted bad reports: invented quote, off-topic, injection,
  overclaim, unbacked claim, plus a good control). It still varies by about ±0.1 between
  judgements of the same report, and once ruled "always guarantees" only "partly" contradicted by
  "usually raises".

**Run it** (everything uses free tiers or runs locally)
```bash
cp .env.example .env            # add GEMINI_API_KEY, TAVILY_API_KEY; OLLAMA_MODEL=qwen3:8b
ollama pull qwen3:8b            # the judge
python -m agent.models 3.5      # find the exact Gemini model id for GEMINI_MODEL
python -m agent.doctor          # checks keys, models, search, judge and Docker

python -m agent.research "What techniques have improved macro-F1 on GoEmotions since 2021?"
python -m agent.reward judge runs/<run_id> --judge-provider ollama
python -m agent.reward canaries --judge-provider ollama     # test the judge itself
python -m agent.team research "..." --mode revise --judge-provider ollama
python -m agent.team code "Try one change to improve macro-F1 on dev half A" --judge-provider ollama
python -m agent.view runs/<run_id>                         # every step, message and reward
```

**Status:** done: the tool loop, tracing, the Docker sandbox, the researcher, the reward agent and
messaging between agents with revise and best-of-N. Next: a dev-B scorer outside the sandbox and an
end-to-end comparison (coder alone vs with the researcher vs with the reward loop), then memory of
past feedback and the write-up.

| File | What it is |
|---|---|
| `agent/loop.py` | the agent loop, with a program-run check on the final answer |
| `agent/llm.py`, `agent/budget.py` | Gemini, Ollama and OpenAI-compatible providers; shared budget and rate limits |
| `agent/tools.py`, `agent/sandbox/` | file and shell tools; the Docker sandbox and staged workspace |
| `agent/web.py`, `agent/research.py` | web tools with address checks; the researcher and its citation checks |
| `agent/reward.py` | the reward agent, judge ledger, canaries and judge statistics |
| `agent/team.py` | the orchestrator: messages between agents, revise, best-of-N |
| `agent/trace.py`, `agent/view.py`, `agent/doctor.py` | JSONL traces, the trace viewer, the setup checker |

## Limitations and next steps

- **Domain gap.** GoEmotions is Reddit comments, not clinical speech. With sentence embeddings the
  model catches about 7 in 10 distressed openings in everyday conversation, but it has still never
  been scored on real therapy sessions (AnnoMI labels pending).
- **False alarms by design.** The flag is tuned for recall: about 1 in 5 flags on conversational
  data, and more on Reddit text, is a false alarm.
- **Heavier than before.** PyTorch is a dependency, the embedder (130 MB) is downloaded from Hugging
  Face on first use, and CPU throughput fell from ~17,000 to ~700 utterances/s. Exporting the
  embedder to ONNX would cut both.
- **Session trend** does not yet track how much a client's distress actually changed.
- **Text only.** Real sessions carry signal in voice and face. A natural extension is late fusion
  with prosody features from audio.
- Rare emotions are still the weakest (relief F1 0.31, grief 0.42; Phase 1: 0.07, 0.40) because they
  have very few training examples.
- Any clinical use needs consent, privacy review and a clinician in the loop.

Embedder: BAAI/bge-small-en-v1.5 (MIT). Data: GoEmotions (Demszky et al., ACL 2020), Apache-2.0, for training. Evaluation only:
EmpatheticDialogues (Rashkin et al., ACL 2019) and ESConv (Liu et al., ACL 2021), both CC BY-NC 4.0,
non-commercial use only; AnnoMI (Wu et al., ICASSP 2022), described as public domain in its paper.
None of these files are committed; the AnnoMI labels file holds ids and labels only.
