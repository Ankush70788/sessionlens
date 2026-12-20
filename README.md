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
- Most expressed emotions: approval (2), admiration (1), confusion (1), fear (1), annoyance (1)
- Distress signal: mean 0.19; first half 0.36, second half 0.02 (eased)
### Moments to revisit
- Turn 3: "That everyone will see I don't know what I'm doing. I feel like a fraud and I'm scared of being found out." (confusion, fear)
- Turn 5: "After my dad passed last year I stopped caring about work ..." (annoyance, caring, disappointment)
```
(`examples/demo_session.txt` is a short synthetic transcript written for this demo.)

## Results (held-out GoEmotions test set, 5,427 comments, scored once)

| Metric | SessionLens | Reference |
|---|---|---|
| Macro-F1, 28 emotions | **0.473** | BERT-base in the GoEmotions paper: 0.46 |
| Macro-F1, Ekman 6 + neutral | **0.590** | BERT-base in the paper: 0.64 |
| Distress detection F1 / precision / recall | **0.587 / 0.616 / 0.560** | — |
| Single-utterance latency p50 / p95 | **3.0 ms / 3.4 ms** | 2 vCPU, no GPU |
| Batch throughput | **~9,000 utterances/s** | |
| `/v1/session` for a 12-turn session (p50) | **16.6 ms** | |
| Training time / model size | 60 s / 30.5 MB | |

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

## Does it work on therapy-style speech? (dev half, baseline v5)

GoEmotions is Reddit comments, so the model is also scored on three conversational sets. They are
used only for evaluation, never for training, and each is split once by conversation into a
**dev half** (to compare ideas) and a **locked test half** (scored only for a release).

| Set | What is scored | n | Precision | Recall | F1 | AUROC |
|---|---|---|---|---|---|---|
| GoEmotions test (for comparison) | distress in a Reddit comment | 5,427 | 0.616 | 0.560 | 0.587 | — |
| EmpatheticDialogues | distress in the speaker's opening line | 1,923 | 0.816 | **0.392** | 0.530 | 0.706 |
| ESConv | distress in the seeker's own problem description | 504 | — | **0.466** | — | — |
| ESConv | at least one seeker turn flagged in a distress chat | 504 | — | 0.869 | — | — |
| AnnoMI | client turns, hand-labelled | pending | | | | |

- **Recall drops from 0.56 to about 0.4 on conversational speech**: the model misses most distress
  that isn't put in Reddit-style words. This is the main thing to improve.
- **Session trend:** every ESConv seeker reported feeling better by the end of the chat. SessionLens
  said "eased" for 50% of them; the correlation between the drop the seeker reported and the drop the
  model measured is weak (Spearman 0.10). This set can't test a session that gets worse.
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
- `scripts/train_final.py` trains v5, scores test, benchmarks latency

"Distress" = any of fear, nervousness, sadness, grief, remorse, disappointment, embarrassment.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py      # GoEmotions + the therapy-style eval sets
python scripts/train_final.py        # ~1 min on a laptop CPU
python -m sessionlens.cli examples/demo_session.txt
uvicorn sessionlens.api:app --port 8000
pytest -q
```

## Limitations and next steps

- **Domain gap.** GoEmotions is Reddit comments, not clinical speech. In the demo, "I barely slept
  and I keep worrying" is not flagged. The next step is fine-tuning on counselling dialogue.
- **Text only.** Real sessions carry signal in voice and face. A natural extension is late fusion
  with prosody features from audio.
- Rare emotions are weak (relief F1 0.08, grief 0.22) because they have very few training examples.
- Any clinical use needs consent, privacy review and a clinician in the loop.

Data: GoEmotions (Demszky et al., ACL 2020), Apache-2.0, for training. Evaluation only:
EmpatheticDialogues (Rashkin et al., ACL 2019) and ESConv (Liu et al., ACL 2021), both CC BY-NC 4.0,
non-commercial use only; AnnoMI (Wu et al., ICASSP 2022), described as public domain in its paper.
None of these files are committed; the AnnoMI labels file holds ids and labels only.
