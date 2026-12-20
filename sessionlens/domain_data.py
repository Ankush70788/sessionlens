"""Therapy-style evaluation sets, used ONLY for evaluation (never for training).

Each set is split once, deterministically, into a "dev" half (use it to compare ideas) and a
"test" half (score it only for a release). Splits are by conversation / transcript, so turns of
one conversation never appear in both halves.

- EmpatheticDialogues (Rashkin et al., ACL 2019; CC BY-NC 4.0): the speaker's opening line,
  labelled distress / no distress through the conversation's emotion label. Balanced, so it gives
  precision AND recall. Everyday conversation, not therapy.
- ESConv (Liu et al., ACL 2021; CC BY-NC 4.0): emotional-support chats. Every seeker is in some
  distress, so it measures recall only; the seeker's self-reported emotion intensity before and
  after the chat checks the session trend.
- AnnoMI (Wu et al., ICASSP 2022): motivational-interviewing transcripts. It has no emotion
  labels: distress labels are added by hand with scripts/label_annomi.py.

Files are fetched into data/domain/ by scripts/download_data.py.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .data import DATA_DIR

DOMAIN_DIR = DATA_DIR / "domain"
LABELS_DIR = Path(__file__).resolve().parent.parent / "labels"
ANNOMI_LABELS = LABELS_DIR / "annomi_distress.csv"

SPLITS = ("dev", "test")

# EmpatheticDialogues emotion -> distress, mirroring sessionlens.data.DISTRESS
# (fear, nervousness, sadness, grief, remorse, disappointment, embarrassment).
ED_DISTRESS = {"afraid", "terrified", "anxious", "apprehensive", "sad", "devastated", "lonely",
               "guilty", "ashamed", "embarrassed", "disappointed"}
ED_NOT_DISTRESS = {"caring", "confident", "content", "excited", "faithful", "grateful", "hopeful",
                   "impressed", "joyful", "proud", "prepared", "trusting"}
# Left out on purpose: negative but outside our distress definition (angry, annoyed, furious,
# disgusted, jealous) and ambiguous (nostalgic, sentimental, anticipating, surprised).

# ESConv emotion types that fall under our distress definition (anger and disgust do not).
ESCONV_DISTRESS = {"anxiety", "depression", "sadness", "fear", "shame", "nervousness", "guilt",
                   "pain"}


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def _fix(text: str) -> str:
    return " ".join(text.replace("_comma_", ",").split())


# ---------------------------------------------------------------- EmpatheticDialogues
def load_empathetic(split: str, data_dir: Path = DOMAIN_DIR) -> tuple[list[str], list[int], list[str]]:
    """Speaker's opening utterance, a 0/1 distress label and the source emotion.

    Our dev half = ED's valid.csv, our test half = ED's test.csv (they hold different conversations).
    """
    _check_split(split)
    path = data_dir / "empatheticdialogues" / ("valid.csv" if split == "dev" else "test.csv")
    texts, labels, emotions = [], [], []
    with path.open(encoding="utf-8") as f:
        rows = csv.reader(f)
        next(rows)  # header: conv_id,utterance_idx,context,prompt,speaker_idx,utterance,...
        for row in rows:
            if len(row) < 6 or row[1] != "1":
                continue
            emo = row[2]
            if emo in ED_DISTRESS or emo in ED_NOT_DISTRESS:
                texts.append(_fix(row[5]))
                labels.append(int(emo in ED_DISTRESS))
                emotions.append(emo)
    return texts, labels, emotions


# ---------------------------------------------------------------- ESConv
@dataclass
class SupportChat:
    index: int
    emotion_type: str
    problem_type: str
    situation: str           # seeker's own description of the problem, written before the chat
    transcript: str          # "Seeker: ...\nSupporter: ..." lines, ready for session.analyze
    initial_intensity: int   # seeker's self-reported emotion intensity, 1-5, before the chat
    final_intensity: int     # ... and after it

    @property
    def is_distress(self) -> bool:
        return self.emotion_type in ESCONV_DISTRESS


def load_esconv(split: str, data_dir: Path = DOMAIN_DIR) -> list[SupportChat]:
    """Conversations with an even position go to dev, odd to test."""
    _check_split(split)
    raw = json.loads((data_dir / "ESConv.json").read_text(encoding="utf-8"))
    out = []
    for i, c in enumerate(raw):
        if i % 2 != (0 if split == "dev" else 1):
            continue
        lines = [f"{'Seeker' if t['speaker'] == 'seeker' else 'Supporter'}: {_fix(t['content'])}"
                 for t in c["dialog"] if t["content"].strip()]
        s = c["survey_score"]["seeker"]
        try:
            init, final = int(s["initial_emotion_intensity"]), int(s["final_emotion_intensity"])
        except (KeyError, ValueError):
            continue  # a few chats lack the survey
        out.append(SupportChat(i, c["emotion_type"], c["problem_type"], _fix(c["situation"]),
                               "\n".join(lines), init, final))
    return out


# ---------------------------------------------------------------- AnnoMI
def load_annomi_client_turns(data_dir: Path = DOMAIN_DIR) -> pd.DataFrame:
    """Every client turn with the therapist turn just before it (for context while labelling)."""
    d = pd.read_csv(data_dir / "AnnoMI-simple.csv")
    d = d.sort_values(["transcript_id", "utterance_id"])
    d["prev_text"] = d.groupby("transcript_id")["utterance_text"].shift(1).fillna("")
    c = d[d["interlocutor"] == "client"]
    return c[["transcript_id", "utterance_id", "topic", "prev_text", "utterance_text"]].reset_index(drop=True)


def annomi_split_of(transcript_id: int) -> str:
    """Whole transcripts go to one half: even ids to dev, odd to test."""
    return "dev" if int(transcript_id) % 2 == 0 else "test"


def load_annomi_labelled(split: str, data_dir: Path = DOMAIN_DIR,
                         labels_path: Path = ANNOMI_LABELS) -> tuple[list[str], list[int]]:
    """Hand-labelled client turns of one split. Rows labelled 'unsure' are left out."""
    _check_split(split)
    if not labels_path.exists():
        return [], []
    lab = pd.read_csv(labels_path)
    lab = lab[lab["distress"].isin([0, 1])]
    turns = load_annomi_client_turns(data_dir)
    m = lab.merge(turns, on=["transcript_id", "utterance_id"], how="inner")
    m = m[m["transcript_id"].map(annomi_split_of) == split]
    return m["utterance_text"].tolist(), m["distress"].astype(int).tolist()
