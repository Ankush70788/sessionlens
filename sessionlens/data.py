"""Load the GoEmotions dataset (Demszky et al., ACL 2020) and its label groupings.

The raw files come from github.com/google-research/google-research/tree/master/goemotions/data
and are fetched by scripts/download_data.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]

EKMAN = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism",
            "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"],
}

# Emotions a clinician would want surfaced as possible distress in a session.
DISTRESS = ["fear", "nervousness", "sadness", "grief", "remorse", "disappointment",
            "embarrassment"]


def load_split(split: str, data_dir: Path = DATA_DIR) -> tuple[list[str], np.ndarray]:
    """Return texts and a (n, 28) multi-hot label matrix for train / dev / test."""
    df = pd.read_csv(data_dir / f"{split}.tsv", sep="\t", header=None,
                     names=["text", "labels", "id"], quoting=3, keep_default_na=False)
    y = np.zeros((len(df), len(EMOTIONS)), dtype=np.int8)
    for i, labs in enumerate(df["labels"].astype(str)):
        for lab in labs.split(","):
            y[i, int(lab)] = 1
    return df["text"].tolist(), y


def to_group(y: np.ndarray, groups: dict[str, list[str]]) -> np.ndarray:
    """Collapse 28 fine labels into coarser groups (any member present -> group present)."""
    idx = {e: i for i, e in enumerate(EMOTIONS)}
    out = np.zeros((y.shape[0], len(groups)), dtype=np.int8)
    for j, members in enumerate(groups.values()):
        out[:, j] = y[:, [idx[m] for m in members]].max(axis=1)
    return out


def to_distress(y: np.ndarray) -> np.ndarray:
    idx = [EMOTIONS.index(e) for e in DISTRESS]
    return y[:, idx].max(axis=1)


def group_scores(p: np.ndarray, groups: dict[str, list[str]]) -> np.ndarray:
    """Group probability = max over member probabilities."""
    idx = {e: i for i, e in enumerate(EMOTIONS)}
    return np.stack([p[:, [idx[m] for m in mem]].max(axis=1) for mem in groups.values()], 1)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
