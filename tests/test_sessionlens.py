from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from sessionlens.data import EKMAN, EMOTIONS, to_distress, to_group
from sessionlens.model import tune_thresholds
from sessionlens.session import parse_transcript

ROOT = Path(__file__).resolve().parent.parent
HAS_MODEL = (ROOT / "models" / "sessionlens.joblib").exists()


def test_group_and_distress_mapping():
    y = np.zeros((2, len(EMOTIONS)), dtype=np.int8)
    y[0, EMOTIONS.index("grief")] = 1
    y[1, EMOTIONS.index("gratitude")] = 1
    g = to_group(y, EKMAN)
    assert g[0, list(EKMAN).index("sadness")] == 1
    assert g[1, list(EKMAN).index("joy")] == 1
    assert to_distress(y).tolist() == [1, 0]


def test_threshold_tuning_finds_separating_cut():
    y = np.array([[0], [0], [1], [1]])
    p = np.array([[0.1], [0.2], [0.35], [0.4]])
    t = tune_thresholds(y, p)[0]
    assert 0.2 < t <= 0.35


def test_parse_transcript_handles_continuations():
    raw = "Therapist: hi\nClient: I feel\nreally tired\nTherapist: ok"
    assert parse_transcript(raw) == [("Therapist", "hi"), ("Client", "I feel really tired"),
                                     ("Therapist", "ok")]


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/train_final.py first")
def test_api_session_endpoint():
    from sessionlens.api import app
    c = TestClient(app)
    r = c.post("/v1/session", json={"transcript": (ROOT / "examples" / "demo_session.txt").read_text()})
    assert r.status_code == 200
    body = r.json()
    assert body["client_turns"] == 6
    assert "Session pre-note" in body["note_markdown"]
    assert c.post("/v1/session", json={"transcript": "Therapist: hi"}).status_code == 422


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/train_final.py first")
def test_obvious_emotions():
    from sessionlens.api import get_model
    m = get_model()
    pred = m.predict(["Thank you so much, I really appreciate it!", "I am so scared of tomorrow"])
    assert pred[0, EMOTIONS.index("gratitude")] == 1
    assert m.predict_distress(["I am so scared of tomorrow"])[0] == 1
