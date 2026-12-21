"""FastAPI service: POST a transcript, get the emotion timeline and a draft pre-note.

Run:  uvicorn sessionlens.api:app --port 8000
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model import EmotionModel
from .session import analyze, draft_note

MODEL_PATH = Path(os.environ.get("SESSIONLENS_MODEL",
                                 Path(__file__).resolve().parent.parent / "models" / "sessionlens.joblib"))

@lru_cache(maxsize=1)
def get_model() -> EmotionModel:
    return EmotionModel.load(MODEL_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load the model and the embedding network at startup, so the first request is not slow.
    get_model().scores(["warm up"])
    yield


app = FastAPI(title="SessionLens", version="0.2.0", lifespan=lifespan)


class SessionIn(BaseModel):
    transcript: str = Field(..., description="One turn per line, 'Speaker: text'")
    client_label: str = "Client"


class UtteranceIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/emotions")
def emotions(body: UtteranceIn):
    m = get_model()
    sc = m.scores(body.texts)
    return [{"text": t, "emotions": [m.labels[j] for j, v in enumerate(row) if v],
             "distress": round(float(d), 3), "distress_flag": bool(f)}
            for t, row, d, f in zip(body.texts, sc["labels"], sc["distress"], sc["flag"])]


@app.post("/v1/session")
def session(body: SessionIn):
    t0 = time.perf_counter()
    try:
        report = analyze(body.transcript, get_model(), body.client_label)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    report["note_markdown"] = draft_note(report)
    report["processing_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return report
