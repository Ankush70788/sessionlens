"""python -m sessionlens.cli examples/demo_session.txt"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .api import MODEL_PATH
from .model import EmotionModel
from .session import analyze, draft_note


def main():
    ap = argparse.ArgumentParser(description="Emotion timeline + draft pre-note for a session transcript")
    ap.add_argument("transcript", type=Path)
    ap.add_argument("--client", default="Client")
    ap.add_argument("--json", action="store_true", help="print the full JSON report")
    a = ap.parse_args()
    report = analyze(a.transcript.read_text(), EmotionModel.load(MODEL_PATH), a.client)
    print(json.dumps(report, indent=2) if a.json else draft_note(report))


if __name__ == "__main__":
    main()
