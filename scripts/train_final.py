"""Train the selected config (v5), tune thresholds on the full dev split, score the
untouched test split once, benchmark latency, and save the model."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sessionlens.data import EMOTIONS, load_split  # noqa: E402
from sessionlens.metrics import evaluate, per_label_f1  # noqa: E402
from sessionlens.model import Config, EmotionModel  # noqa: E402

SELECTED = Config(char_ngrams=(2, 5), tune_thresholds=True, C=2.0)


def main():
    tr_x, tr_y = load_split("train")
    dv_x, dv_y = load_split("dev")
    te_x, te_y = load_split("test")

    t0 = time.time()
    model = EmotionModel(SELECTED).fit(tr_x, tr_y, dv_x, dv_y)
    train_s = time.time() - t0

    pred = model.predict(te_x)
    test = evaluate(te_y, pred)

    # Latency: single utterance (p50 / p95) and batched throughput.
    sample = te_x[:500]
    for t in sample[:20]:
        model.predict([t])
    lat = []
    for t in sample:
        s = time.perf_counter()
        model.predict([t])
        lat.append((time.perf_counter() - s) * 1000)
    s = time.perf_counter()
    model.predict(te_x)
    batch_s = time.perf_counter() - s

    path = ROOT / "models" / "sessionlens.joblib"
    path.parent.mkdir(exist_ok=True)
    model.save(path)

    out = {
        "config": SELECTED.__dict__,
        "split_sizes": {"train": len(tr_x), "dev": len(dv_x), "test": len(te_x)},
        "test": test,
        "per_label_f1_test": per_label_f1(te_y, pred, EMOTIONS),
        "latency_ms_single_p50": round(float(np.percentile(lat, 50)), 2),
        "latency_ms_single_p95": round(float(np.percentile(lat, 95)), 2),
        "throughput_utterances_per_s": round(len(te_x) / batch_s),
        "train_seconds": round(train_s, 1),
        "model_size_mb": round(path.stat().st_size / 1e6, 1),
        "hardware": f"{platform.processor() or platform.machine()}, 2 vCPU, no GPU",
    }
    (ROOT / "results" / "final_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_label_f1_test"}, indent=2))


if __name__ == "__main__":
    main()
