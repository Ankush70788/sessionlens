# SessionLens

**Emotion timeline and draft session notes from therapy transcripts, on CPU in milliseconds.**

Therapists spend a large share of their time writing notes after each session. SessionLens takes a
`Speaker: text` transcript, detects 28 fine-grained emotions in every client turn, tracks a
*distress signal* across the session, flags the moments worth revisiting, and drafts a short
pre-note for the therapist to review. It is a note-taking aid, **not** a diagnostic tool.

```
$ python -m sessionlens.cli examples/demo_session.txt
## Session pre-note (auto-draft, review before saving)
- Client turns analysed: 6
- Most expressed emotions: approval (2), admiration (1), fear (1), caring (1), disappointment (1)
- Distress signal: mean 0.55; first half 0.80, second half 0.30 (eased)
### Moments to revisit
- Turn 1: "Honestly not great. I barely slept and I keep worrying that I'll mess up the presentation on Friday." (possible nervousness; labels: admiration)
- Turn 3: "That everyone will see I don't know what I'm doing. I feel like a fraud and I'm scared of being found out." (possible fear; labels: fear)
- Turn 5: "After my dad passed last year I stopped caring about work ..." (possible disappointment; labels: caring, disappointment, sadness)
```
(`examples/demo_session.txt` is a short synthetic transcript written for this demo.)

## Results (held-out GoEmotions test set, 5,427 comments, scored once)

| Metric | SessionLens | Reference |
|---|---|---|
| Macro-F1, 28 emotions | **0.483** (v5: 0.473) | BERT-base in the GoEmotions paper: 0.46 |
| Macro-F1, Ekman 6 + neutral | **0.595** (v5: 0.590) | BERT-base in the paper: 0.64 |
| Distress recall / precision / F2 | **0.725 / 0.394 / 0.621** (v5: 0.560 / 0.616 / 0.570) | — |
| Single-utterance latency p50 / p95 | **1.6 ms / 1.8 ms** | Apple M-series, 10 CPUs, no GPU |
| Batch throughput | **~17,000 utterances/s** | |
| `/v1/session` for the 12-line demo (p50) | **2.5 ms** | one feature pass per request |
| Training time / model size | 46 s / 33 MB | |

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

## Does it work on therapy-style speech?

GoEmotions is Reddit comments, so the model is also scored on three conversational sets. They are
used only for evaluation, never for training, and each is split once by conversation into a
**dev half** (to compare ideas) and a **locked test half** (scored only for a release).

| Set | What is scored | n | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|---|---|
Distress, v5 → current model. Dev halves; the locked test halves were scored once for this release.

| Set | What is scored | n (dev / test) | v5 dev P / R | Current dev P / R / F1 | Current **test** P / R / F1 |
|---|---|---|---|---|---|
| EmpatheticDialogues | distress in the speaker's opening line | 1,923 / 1,764 | 0.816 / 0.392 | 0.645 / **0.637** / 0.641 | 0.622 / **0.617** / 0.620 |
| ESConv | distress in the seeker's own problem description | 504 / 511 | — / 0.466 | — / **0.746** / — | — / **0.730** / — |
| AnnoMI | client turns, hand-labelled | pending | | | |

- **The domain gap shrank:** recall on conversational speech went from about 0.4 to about 0.62–0.75.
  Precision is about 0.63, so roughly one flag in three is a false alarm.
- **The session trend is still weak.** Every ESConv seeker reported feeling better by the end; the
  model says "eased" for about 75% of them, but the size of the drop it measures does not track the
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
transcript ──parse──> client turns ──TF-IDF (word 1-2g + char 2-5g)──> 28 one-vs-rest LR heads
                                                                        │ per-label thresholds
                    pre-note <── timeline, distress trend, flagged turns ┘
```

- `sessionlens/model.py` features, classifier, threshold tuning
- `sessionlens/session.py` transcript parsing, timeline, distress trend, note draft
- `sessionlens/api.py` FastAPI service (`/v1/emotions`, `/v1/session`)
- `sessionlens/domain_data.py` loaders and dev/test splits for the therapy-style eval sets
- `scripts/eval_domain.py`, `scripts/label_annomi.py` therapy-style evaluation and hand labelling
- `scripts/iterate.py`, `scripts/ensemble_check.py` the experiments above
- `scripts/phase1.py` the Phase 1 experiments (bootstrap-judged)
- `scripts/train_final.py` trains the selected model on train + dev, scores test, benchmarks latency

"Distress" = any of fear, nervousness, sadness, grief, remorse, disappointment, embarrassment.
A flagged turn names its *distress cue*: the distress emotion furthest above its own cut-off.

## Run it

```bash
pip install -r requirements.txt   # Python 3.12; scikit-learn is pinned (the model is a pickle)
python scripts/download_data.py      # GoEmotions + the therapy-style eval sets
python scripts/train_final.py        # ~1 min on a laptop CPU
python -m sessionlens.cli examples/demo_session.txt
uvicorn sessionlens.api:app --port 8000
pytest -q
```

## Limitations and next steps

- **Domain gap.** GoEmotions is Reddit comments, not clinical speech. Phase 1 raised recall on
  conversational speech to about 0.62–0.75 (the demo's "I barely slept and I keep worrying" is now
  flagged), but the emotion labels can still be off: that turn is labelled "admiration". Sentence
  embeddings or a small transformer (Phase 2–3) are the next step.
- **More false alarms by design.** Tuning for recall means about one flag in three is a false alarm.
- **Session trend** does not yet track how much a client's distress actually changed.
- **Text only.** Real sessions carry signal in voice and face. A natural extension is late fusion
  with prosody features from audio.
- Rare emotions are weak (relief F1 0.07, grief 0.40) because they have very few training examples.
- Any clinical use needs consent, privacy review and a clinician in the loop.

Data: GoEmotions (Demszky et al., ACL 2020), Apache-2.0, for training. Evaluation only:
EmpatheticDialogues (Rashkin et al., ACL 2019) and ESConv (Liu et al., ACL 2021), both CC BY-NC 4.0,
non-commercial use only; AnnoMI (Wu et al., ICASSP 2022), described as public domain in its paper.
None of these files are committed; the AnnoMI labels file holds ids and labels only.
