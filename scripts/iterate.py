"""Run the model iterations. Every design choice is judged on the DEV split only;
the TEST split is scored once at the end for the chosen model (scripts/train_final.py)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sessionlens.data import EMOTIONS, load_split  # noqa: E402
from sessionlens.metrics import evaluate  # noqa: E402
from sessionlens.model import Config, EmotionModel  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "iterations.json"

ITERATIONS = [
    ("v1 word 1-2gram TF-IDF + LR, threshold 0.5", Config()),
    ("v2 + char 2-5gram TF-IDF", Config(char_ngrams=(2, 5))),
    ("v3 + per-label thresholds tuned on dev", Config(char_ngrams=(2, 5), tune_thresholds=True)),
    ("v4 + balanced class weights", Config(char_ngrams=(2, 5), tune_thresholds=True,
                                           class_weight="balanced")),
    ("v5 C=2 (more regularisation)", Config(char_ngrams=(2, 5), tune_thresholds=True, C=2.0)),
    ("v6 C=8 (less regularisation)", Config(char_ngrams=(2, 5), tune_thresholds=True, C=8.0)),
    ("v7 C=1", Config(char_ngrams=(2, 5), tune_thresholds=True, C=1.0)),
    ("v8 C=2 + dedicated distress head", Config(char_ngrams=(2, 5), tune_thresholds=True, C=2.0,
                                                distress_head=True)),
]


def main(only: list[int] | None = None):
    tr_x, tr_y = load_split("train")
    dv_x, dv_y = load_split("dev")

    # v0: majority baseline (always predict "neutral")
    base = np.zeros_like(dv_y)
    base[:, EMOTIONS.index("neutral")] = 1
    hb = np.random.default_rng(0).permutation(len(dv_x))[len(dv_x) // 2:]
    results = [{"name": "v0 always 'neutral' baseline", **evaluate(dv_y[hb], base[hb]),
                "eval_on": "dev half B"}]
    print(results[0])

    for k, (name, cfg) in enumerate(ITERATIONS, start=1):
        if only and k not in only:
            continue
        t0 = time.time()
        # Threshold tuning on dev then scoring on dev would leak; tune on half of dev, score on the other half.
        if cfg.tune_thresholds:
            rng = np.random.default_rng(0)
            idx = rng.permutation(len(dv_x))
            a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
            m = EmotionModel(cfg).fit(tr_x, tr_y, [dv_x[i] for i in a], dv_y[a])
            bx = [dv_x[i] for i in b]
            met = evaluate(dv_y[b], m.predict(bx), m.predict_distress(bx))
            met["eval_on"] = "dev half B (thresholds tuned on dev half A)"
        else:
            m = EmotionModel(cfg).fit(tr_x, tr_y)
            # Score on the same dev half B so every row is comparable.
            rng = np.random.default_rng(0)
            b = rng.permutation(len(dv_x))[len(dv_x) // 2:]
            met = evaluate(dv_y[b], m.predict([dv_x[i] for i in b]))
            met["eval_on"] = "dev half B"
        met["train_seconds"] = round(time.time() - t0, 1)
        results.append({"name": name, **met})
        print(results[-1], flush=True)

    OUT.parent.mkdir(exist_ok=True)
    if only and OUT.exists():  # merge partial reruns into the existing log
        old = {r["name"]: r for r in json.loads(OUT.read_text())}
        old.update({r["name"]: r for r in results})
        results = sorted(old.values(), key=lambda r: r["name"])
    OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or None)
