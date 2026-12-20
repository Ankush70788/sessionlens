"""Hand-label AnnoMI client turns for distress, one key per turn.

  python scripts/label_annomi.py           # label (resumes where you stopped)
  python scripts/label_annomi.py --n 400   # a bigger sample

The model's guess is deliberately NOT shown: seeing it would pull your answer toward it, and
then the test set would partly measure the model against itself.

Labels are saved after every answer to labels/annomi_distress.csv as ids only
(transcript_id, utterance_id, distress); the text stays in the downloaded AnnoMI file.
"""
from __future__ import annotations

import argparse
import csv
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sessionlens.domain_data import ANNOMI_LABELS, load_annomi_client_turns  # noqa: E402

GUIDE = """\
Does the CLIENT turn express distress: fear, worry, nervousness, sadness, grief, guilt/remorse,
disappointment, shame or embarrassment? Judge the client's own feeling, not the topic.
  y = distress    n = no distress    u = unsure (left out of scoring)    q = save and quit
"""
KEYS = {"y": 1, "n": 0, "u": -1}


def sample(n: int, min_words: int, seed: int):
    turns = load_annomi_client_turns()
    turns = turns[turns["utterance_text"].str.split().str.len() >= min_words]
    return turns.sample(n=min(n, len(turns)), random_state=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-words", type=int, default=6, help="skip back-channel turns like 'Mm-hmm.'")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    done = set()
    if ANNOMI_LABELS.exists():
        with ANNOMI_LABELS.open() as f:
            done = {(int(r["transcript_id"]), int(r["utterance_id"])) for r in csv.DictReader(f)}
    todo = [r for r in sample(a.n, a.min_words, a.seed).itertuples()
            if (r.transcript_id, r.utterance_id) not in done]
    if not todo:
        print(f"All {len(done)} sampled turns are labelled: {ANNOMI_LABELS.relative_to(ROOT)}")
        return

    ANNOMI_LABELS.parent.mkdir(parents=True, exist_ok=True)
    new = not ANNOMI_LABELS.exists()
    wrap = lambda s, w=96: textwrap.fill(s, w, initial_indent="    ", subsequent_indent="    ")  # noqa: E731
    print(GUIDE)
    with ANNOMI_LABELS.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["transcript_id", "utterance_id", "distress"])
        for k, r in enumerate(todo, start=len(done) + 1):
            print(f"\n[{k}/{len(done) + len(todo)}]  topic: {r.topic}")
            if r.prev_text:
                print("  Therapist:\n" + wrap(r.prev_text[:400]))
            print("  CLIENT:\n" + wrap(r.utterance_text))
            while True:
                try:
                    key = input("  distress? [y/n/u/q] ").strip().lower()
                except EOFError:
                    key = "q"
                if key == "q":
                    print(f"\nSaved. Labelled {k - 1} so far; run again to continue.")
                    return
                if key in KEYS:
                    w.writerow([r.transcript_id, r.utterance_id, KEYS[key]])
                    f.flush()
                    break
    print(f"\nDone: {ANNOMI_LABELS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
