"""Phase 2: add sentence embeddings (meaning, not just words) to the Phase 1 model.

TF-IDF only sees words: "I barely slept" and "insomnia is wrecking me" share none. A sentence
embedding model maps both to nearby vectors. Two ways to combine it with TF-IDF are tried:
  - late fusion: w * P(tf-idf model) + (1 - w) * P(embedding model)
  - concatenation: one logistic regression on [tf-idf features | alpha * embedding]

Protocol (stricter than Phase 1, because more variants are tried):
  - every setting (embedding model, C, w, alpha) is chosen on 5-fold out-of-fold (OOF)
    predictions on TRAIN only;
  - only the chosen finalists are scored on dev and judged by the same paired bootstrap rule
    (better in >= 95% of 1,000 resamples) against the Phase 1 system.

  python scripts/phase2.py      # embeddings and fits are cached in data/cache/

Writes results/phase2.json.
"""
from __future__ import annotations

import json
import statistics
import time

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier

import phase1 as p1  # scripts/ is on sys.path when this file is run directly

ROOT = p1.ROOT
OUT = ROOT / "results" / "phase2.json"
CACHE = ROOT / "data" / "cache" / "embeddings"

EMBEDDERS = {
    "MiniLM-L6": "sentence-transformers/all-MiniLM-L6-v2",   # 22M params, 384 dims
    "bge-small": "BAAI/bge-small-en-v1.5",                   # 33M params, 384 dims
    "mpnet-base": "sentence-transformers/all-mpnet-base-v2", # 110M params, 768 dims
}
SETS = {"train": p1.TR_X, "dev": p1.DV_X, "ed": p1.ED_X, "es": p1.ES_X}


# ---------------------------------------------------------------- embeddings
def _encoder(name: str, device: str | None = None):
    import torch
    from sentence_transformers import SentenceTransformer
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(EMBEDDERS[name], device=device)


def embeddings(name: str) -> dict[str, np.ndarray]:
    CACHE.mkdir(parents=True, exist_ok=True)
    out, enc = {}, None
    for k, texts in SETS.items():
        f = CACHE / f"{name}_{k}.npy"
        if not f.exists():
            enc = enc or _encoder(name)
            t = time.time()
            e = enc.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
            np.save(f, e.astype(np.float32))
            print(f"    embedded {name}/{k}: {len(texts)} texts in {time.time() - t:.0f}s", flush=True)
        out[k] = np.load(f)
    return out


def cpu_latency_ms(name: str, n: int = 60) -> float:
    """Median time to embed ONE utterance on CPU (what a single API call would pay)."""
    enc = _encoder(name, device="cpu")
    texts = p1.DV_X[:n]
    for t in texts[:5]:
        enc.encode([t])
    ts = []
    for t in texts:
        s = time.perf_counter()
        enc.encode([t])
        ts.append((time.perf_counter() - s) * 1000)
    return round(statistics.median(ts), 2)


# ---------------------------------------------------------------- models on embeddings
def _fit_predict(make, X, Y, parts):
    oof = np.zeros(Y.shape, dtype=float)
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):  # same folds as Phase 1
        oof[b] = make().fit(X[a], Y[a]).predict_proba(X[b])
    full = make().fit(X, Y)
    return {"oof": oof, **{k: full.predict_proba(v) for k, v in parts.items()}}


@p1.mem.cache
def emb_probs(name: str, C: float) -> dict:
    E = embeddings(name)
    t = time.time()
    make = lambda: OneVsRestClassifier(LogisticRegression(C=C, max_iter=1000), n_jobs=-1)  # noqa: E731
    P = _fit_predict(make, E["train"], p1.TR_Y, {"dev": E["dev"], "ed": E["ed"], "es": E["es"]})
    print(f"    embedding LR {name} C={C}: {time.time() - t:.0f}s", flush=True)
    return P


@p1.mem.cache
def concat_probs(name: str, alpha: float) -> dict:
    E = embeddings(name)
    X, Xd, Xe, Xs = p1.features(False)
    j = lambda A, k: sparse.hstack([A, sparse.csr_matrix(alpha * E[k])]).tocsr()  # noqa: E731
    t = time.time()
    P = _fit_predict(lambda: p1._ovr(2.0), j(X, "train"), p1.TR_Y,
                     {"dev": j(Xd, "dev"), "ed": j(Xe, "ed"), "es": j(Xs, "es")})
    print(f"    concat {name} alpha={alpha}: {time.time() - t:.0f}s", flush=True)
    return P


def oof_score(P: dict) -> float:
    """Selection metric, computed on TRAIN out-of-fold predictions only."""
    return float(p1.best_f1_per_label(p1.TR_Y, P["oof"]).mean())


def fuse(Pa: dict, Pb: dict, w: float) -> dict:
    return {k: w * Pa[k] + (1 - w) * Pb[k] for k in ("oof", "dev", "ed", "es")}


# ---------------------------------------------------------------- experiment
def main():
    P_tfidf = p1.base_probs(False, 2.0)
    ref = p1.oof_system("Phase 1 labels (TF-IDF, OOF thresholds)", P_tfidf)
    ref_d = p1.oof_system("Phase 1 distress (ratio score, F2)", P_tfidf, distress="ratio", d_beta=2.0)
    selection, rows = {}, {}

    def show(name, sys_, extra=""):
        r = sys_.report()
        rows[name] = r
        print(f"  {name:<52} dev macroF1={r['dev_macro_f1_28']:.4f} | dev distress R/F2="
              f"{r['dev_distress_recall']:.3f}/{r['dev_distress_f2']:.3f} | ED P/R/F2={r['ed_precision']:.3f}/"
              f"{r['ed_recall']:.3f}/{r['ed_f2']:.3f} AUROC={r['ed_auroc']:.3f} | ESConv R={r['esconv_recall']:.3f}"
              f" {extra}", flush=True)

    print("Reference", flush=True)
    selection["tfidf"] = round(oof_score(P_tfidf), 4)
    show(ref.name, ref, f"(OOF {selection['tfidf']})")
    show(ref_d.name, ref_d)

    # 1. Each embedding model alone, with C chosen on OOF, then late fusion with w chosen on OOF.
    best = None
    for name in EMBEDDERS:
        print(f"\n{name}", flush=True)
        Ps = {C: emb_probs(name, C) for C in (1.0, 4.0, 16.0)}
        c_scores = {C: oof_score(P) for C, P in Ps.items()}
        C = max(c_scores, key=c_scores.get)
        show(f"{name} alone (C={C:g})", p1.oof_system(name, Ps[C]), f"(OOF {c_scores[C]:.4f})")
        w_scores = {w: oof_score(fuse(P_tfidf, Ps[C], w)) for w in (0.3, 0.4, 0.5, 0.6, 0.7)}
        w = max(w_scores, key=w_scores.get)
        Pf = fuse(P_tfidf, Ps[C], w)
        show(f"TF-IDF + {name}, late fusion (w={w})", p1.oof_system(name, Pf), f"(OOF {w_scores[w]:.4f})")
        selection[name] = {"C_by_oof": {str(k): round(v, 4) for k, v in c_scores.items()},
                           "w_by_oof": {str(k): round(v, 4) for k, v in w_scores.items()},
                           "chosen_C": C, "chosen_w": w}
        if best is None or w_scores[w] > best[0]:
            best = (w_scores[w], name, f"TF-IDF + {name}, late fusion (w={w})", Pf)

    # 2. Concatenation for the embedding model that won on OOF.
    _, bname, _, _ = best
    print(f"\nConcatenation with {bname}", flush=True)
    for alpha in (1.0, 2.0):
        Pc = concat_probs(bname, alpha)
        s = oof_score(Pc)
        show(f"TF-IDF | {bname} concatenated (alpha={alpha:g})", p1.oof_system(bname, Pc), f"(OOF {s:.4f})")
        selection[f"concat_{bname}_alpha{alpha:g}"] = round(s, 4)
        if s > best[0]:
            best = (s, bname, f"TF-IDF | {bname} concatenated (alpha={alpha:g})", Pc)

    # 3. The single finalist (chosen on OOF) against Phase 1 on dev.
    score, bname, label, P_best = best
    print(f"\nFinalist chosen on OOF: {label} (OOF {score:.4f} vs TF-IDF {selection['tfidf']})", flush=True)
    fin = p1.oof_system(label, P_best)
    fin_d = p1.oof_system(label + " + distress ratio F2", P_best, distress="ratio", d_beta=2.0)
    t_labels = p1.compare_labels(fin, ref)
    t_distress = p1.compare_distress(fin_d, ref_d)
    keep_labels = t_labels["p_better"] >= p1.KEEP_IF
    keep_distress = (t_distress["dev_distress_f2"]["p_better"] >= p1.KEEP_IF
                     and t_distress["ed_f2"]["delta"] >= 0)
    show(fin_d.name, fin_d)
    print(f"  labels vs Phase 1:   {json.dumps(t_labels)} -> {'KEPT' if keep_labels else 'dropped'}")
    print(f"  distress vs Phase 1: {json.dumps(t_distress)} -> {'KEPT' if keep_distress else 'dropped'}")

    print(f"\nCPU latency to embed one utterance ({bname}) ...", flush=True)
    lat = cpu_latency_ms(bname)
    print(f"  {lat} ms", flush=True)

    OUT.write_text(json.dumps({
        "protocol": "settings chosen on 5-fold OOF train predictions; finalist judged on dev by paired "
                    f"bootstrap (keep if better in >= {p1.KEEP_IF:.0%} of 1000 resamples)",
        "oof_selection": selection, "dev_results": rows,
        "finalist": label, "finalist_distress_threshold": fin_d.d_threshold,
        "labels_vs_phase1": {**t_labels, "decision": "KEPT" if keep_labels else "dropped"},
        "distress_vs_phase1": {**t_distress, "decision": "KEPT" if keep_distress else "dropped"},
        "embedding_cpu_latency_ms_single": lat,
    }, indent=2))
    print(f"\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
