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


# ---------------------------------------------------------------- therapy-style eval sets
def test_ed_mapping_is_disjoint():
    from sessionlens.domain_data import ED_DISTRESS, ED_NOT_DISTRESS
    assert not ED_DISTRESS & ED_NOT_DISTRESS


def test_domain_loaders_split_without_overlap(tmp_path):
    import json
    from sessionlens.domain_data import load_empathetic, load_esconv

    ed = tmp_path / "empatheticdialogues"
    ed.mkdir()
    head = "conv_id,utterance_idx,context,prompt,speaker_idx,utterance,selfeval,tags\n"
    (ed / "valid.csv").write_text(head + "c1,1,sad,p,0,I lost my dog_comma_ sadly,,\n"
                                         "c1,2,sad,p,1,Sorry,,\nc2,1,angry,p,0,ugh,,\n")
    (ed / "test.csv").write_text(head + "c3,1,joyful,p,0,Great day!,,\n")
    assert load_empathetic("dev", tmp_path) == (["I lost my dog, sadly"], [1], ["sad"])
    assert load_empathetic("test", tmp_path)[1] == [0]

    chat = lambda emo: {"emotion_type": emo, "problem_type": "x", "situation": "s",
                        "survey_score": {"seeker": {"initial_emotion_intensity": "4",
                                                    "final_emotion_intensity": "2"}},
                        "dialog": [{"speaker": "seeker", "content": "hi\n"},
                                   {"speaker": "supporter", "content": "hello"}]}
    (tmp_path / "ESConv.json").write_text(json.dumps([chat("anxiety"), chat("anger"), chat("sadness")]))
    dev, test = load_esconv("dev", tmp_path), load_esconv("test", tmp_path)
    assert [c.index for c in dev] == [0, 2] and [c.index for c in test] == [1]
    assert dev[0].transcript == "Seeker: hi\nSupporter: hello"
    assert dev[0].is_distress and not test[0].is_distress


# ---------------------------------------------------------------- Phase 1 behaviour
def test_negation_marking_stops_at_clause_end():
    from sessionlens.model import mark_negation
    assert mark_negation("i'm not happy, really") == "i'm not happy_neg, really"
    assert mark_negation("i barely slept") == "i barely slept_neg"


def test_fbeta_threshold_favours_recall_when_beta_is_2():
    # positives at 0.9 and 0.2; three negatives at 0.25 and one at 0.1
    y = np.array([[1], [1], [0], [0], [0], [0]])
    p = np.array([[0.9], [0.2], [0.25], [0.25], [0.25], [0.1]])
    assert tune_thresholds(y, p, beta=1.0)[0] > 0.25   # F1 0.67: keep only the sure positive
    assert tune_thresholds(y, p, beta=2.0)[0] <= 0.2   # F2 0.77: catch both, accept 3 false alarms


@pytest.mark.skipif(not HAS_MODEL, reason="run scripts/train_final.py first")
def test_distress_score_and_flag_agree():
    from sessionlens.api import get_model
    m = get_model()
    sc = m.scores(["I am so scared of tomorrow", "Thanks, that was a lovely day", "ok", "I miss her so much"])
    assert ((sc["distress"] >= 0.5) == (sc["flag"] == 1)).all()
    assert sc["flag"][0] == 1 and sc["flag"][1] == 0


def test_saved_model_does_not_contain_the_embedding_network():
    from sessionlens.model import Config, EmotionModel
    m = EmotionModel(Config(embedder="BAAI/bge-small-en-v1.5"))
    m._encoder = object()  # stands in for the loaded network
    assert "_encoder" not in m.__getstate__()
    assert m._encoder is not None  # the live object keeps it
