"""Train the selected config, score the untouched test split once, benchmark latency, save.

Selected:
- Phase 1 (results/phase1.json): v5 TF-IDF features and C=2, per-label thresholds tuned on 5-fold
  out-of-fold predictions, a distress flag tuned for F2 (recall first), trained on train + dev.
- Phase 2 (results/phase2.json): bge-small sentence embeddings appended to the TF-IDF features.

Training embeds ~49k texts: set SESSIONLENS_DEVICE=mps (Apple) or cuda to make that faster.
Latency is always measured with the embedder on CPU."""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import fbeta_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sessionlens.data import EMOTIONS, load_split, to_distress  # noqa: E402
from sessionlens.metrics import evaluate, per_label_f1  # noqa: E402
from sessionlens.model import Config, EmotionModel  # noqa: E402

SELECTED = Config(char_ngrams=(2, 5), tune_thresholds=True, C=2.0, threshold_source="oof",
                  distress_mode="ratio", distress_beta=2.0,
                  embedder="BAAI/bge-small-en-v1.5", embed_alpha=1.0)


def main():
    tr_x, tr_y = load_split("train")
    dv_x, dv_y = load_split("dev")
    te_x, te_y = load_split("test")

    t0 = time.time()
    model = EmotionModel(SELECTED).fit(tr_x + dv_x, np.vstack([tr_y, dv_y]))
    train_s = time.time() - t0

    sc = model.scores(te_x)
    pred = sc["labels"]
    test = evaluate(te_y, pred, sc["flag"])
    test["distress_f2"] = round(float(fbeta_score(to_distress(te_y), sc["flag"], beta=2)), 4)

    # Latency: single utterance (p50 / p95) and batched throughput.
    if os.environ.get("SESSIONLENS_DEVICE", "cpu") != "cpu":  # benchmark on CPU
        model._encoder = None
        os.environ["SESSIONLENS_DEVICE"] = "cpu"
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
        "trained_on": "train + dev",
        "split_sizes": {"train": len(tr_x), "dev": len(dv_x), "test": len(te_x)},
        "distress_threshold": round(model.distress_threshold, 3),
        "test": test,
        "per_label_f1_test": per_label_f1(te_y, pred, EMOTIONS),
        "latency_ms_single_p50": round(float(np.percentile(lat, 50)), 2),
        "latency_ms_single_p95": round(float(np.percentile(lat, 95)), 2),
        "throughput_utterances_per_s": round(len(te_x) / batch_s),
        "train_seconds": round(train_s, 1),
        "model_size_mb": round(path.stat().st_size / 1e6, 1),
        "hardware": f"{platform.processor() or platform.machine()}, {os.cpu_count()} CPUs, no GPU",
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
    }
    (ROOT / "results" / "final_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_label_f1_test"}, indent=2))


if __name__ == "__main__":
    main()
