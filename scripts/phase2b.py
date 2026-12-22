"""Phase 2b: a distress detector built for the job (the 28 emotion labels are not changed).

Today a turn is flagged when its strongest distress emotion is far enough above that emotion's
cut-off ("ratio" score), with one threshold tuned for F2 on GoEmotions (Reddit) predictions.
Two questions:
  1. Is a dedicated yes/no distress model better? On the concatenated TF-IDF + bge-small features,
     on the embedding alone (which ranked conversational distress best in Phase 2), or a blend.
  2. Should the cut-off be tuned on conversational data instead of Reddit?

Protocol
  - The EmpatheticDialogues (ED) DEV half is split once, at random, into two quarters:
      ED-A: used to choose (blend weight, threshold, and which candidate is the finalist)
      ED-B: used once, to judge the finalist against the current flag.
    The ED and ESConv TEST halves are not touched.
  - Candidates tuned on train instead use 5-fold out-of-fold (OOF) predictions, as before.
  - KEEP the finalist only if, by paired bootstrap (1,000 resamples), it beats the current flag on
    ED-B F2 in >= 95% of resamples AND is not clearly worse on GoEmotions dev F2 (better in >= 5%).

  python scripts/phase2b.py       # needs the Phase 2 caches (scripts/phase2.py)
Writes results/phase2b.json.
"""
from __future__ import annotations

import json
import time

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

import phase1 as p1
import phase2 as p2

ROOT = p1.ROOT
OUT = ROOT / "results" / "phase2b.json"
EMB = "bge-small"
PROB_GRID = np.round(np.arange(0.01, 0.95, 0.01), 2)
RATIO_GRID = np.round(np.arange(0.05, 3.0, 0.01), 2)

Y_TR = p1.to_distress(p1.TR_Y)
Y_DV = p1.to_distress(p1.DV_Y)
Y_ED = p1.ED_Y
_idx = np.random.default_rng(0).permutation(len(Y_ED))
ED_A, ED_B = np.sort(_idx[: len(_idx) // 2]), np.sort(_idx[len(_idx) // 2:])


# ---------------------------------------------------------------- dedicated distress heads
def _oof_and_full(make, X: dict) -> dict:
    oof = np.zeros(len(Y_TR))
    for a, b in KFold(5, shuffle=True, random_state=0).split(X["train"]):
        oof[b] = make().fit(X["train"][a], Y_TR[a]).predict_proba(X["train"][b])[:, 1]
    full = make().fit(X["train"], Y_TR)
    return {"oof": oof, **{k: full.predict_proba(X[k])[:, 1] for k in ("dev", "ed", "es")}}


@p1.mem.cache
def head_concat(C: float) -> dict:
    E = p2.embeddings(EMB)
    Xt, Xd, Xe, Xs = p1.features(False)
    j = lambda A, k: sparse.hstack([A, sparse.csr_matrix(E[k])]).tocsr()  # noqa: E731
    t = time.time()
    out = _oof_and_full(lambda: LogisticRegression(C=C, max_iter=2000, solver="liblinear"),
                        {"train": j(Xt, "train"), "dev": j(Xd, "dev"), "ed": j(Xe, "ed"), "es": j(Xs, "es")})
    print(f"    distress head on TF-IDF | {EMB}, C={C}: {time.time() - t:.0f}s", flush=True)
    return out


@p1.mem.cache
def head_embedding(C: float) -> dict:
    E = p2.embeddings(EMB)
    return _oof_and_full(lambda: LogisticRegression(C=C, max_iter=2000), E)


# ---------------------------------------------------------------- scoring helpers
def f2(y, flag) -> float:
    return p1.fbeta_w(np.ones(len(y)), y, flag, 2)


def tune(y, s, grid) -> float:
    return float(p1.tune_thresholds(np.asarray(y)[:, None], np.asarray(s)[:, None], grid=grid, beta=2)[0])


class Candidate:
    def __init__(self, name: str, s: dict, threshold: float, how: str):
        self.name, self.s, self.t, self.how = name, s, threshold, how
        self.flag = {k: (v >= threshold).astype(np.int8) for k, v in s.items()}

    def row(self) -> dict:
        fe, se = self.flag["ed"], self.s["ed"]
        prec = lambda y, f: float((f & (y == 1)).sum() / max(1, f.sum()))  # noqa: E731
        return {
            "tuned_on": self.how, "threshold": self.t,
            "ed_A_f2": round(f2(Y_ED[ED_A], fe[ED_A]), 4),
            "ed_B_f2": round(f2(Y_ED[ED_B], fe[ED_B]), 4),
            "ed_B_precision": round(prec(Y_ED[ED_B], fe[ED_B]), 4),
            "ed_B_recall": round(float(fe[ED_B][Y_ED[ED_B] == 1].mean()), 4),
            "ed_B_auroc": round(float(roc_auc_score(Y_ED[ED_B], se[ED_B])), 4),
            "goemotions_dev_f2": round(f2(Y_DV, self.flag["dev"]), 4),
            "goemotions_dev_precision": round(prec(Y_DV, self.flag["dev"]), 4),
            "goemotions_dev_recall": round(float(self.flag["dev"][Y_DV == 1].mean()), 4),
            "esconv_recall": round(float(self.flag["es"].mean()), 4),
        }


def main():
    # Current flag (shipped in Phase 2): ratio score on the concatenated model, F2 cut-off on OOF.
    P = p2.concat_probs(EMB, 1.0)
    th = p1.tune_thresholds(p1.TR_Y, P["oof"])
    ratio = {k: (P[k][:, p1.D_IDX] / th[p1.D_IDX]).max(1) for k in ("oof", "dev", "ed", "es")}

    print("Distress heads ...", flush=True)
    H1 = head_concat(2.0)
    e_scores = {C: head_embedding(C) for C in (1.0, 4.0, 16.0)}
    c_emb = max(e_scores, key=lambda C: roc_auc_score(Y_TR, e_scores[C]["oof"]))  # C chosen on OOF
    H2 = e_scores[c_emb]

    def blend(w):
        return {k: w * H1[k] + (1 - w) * H2[k] for k in ("oof", "dev", "ed", "es")}

    ws = np.round(np.arange(0.0, 1.01, 0.1), 1)
    w_oof = max(ws, key=lambda w: f2(Y_TR, blend(w)["oof"] >= tune(Y_TR, blend(w)["oof"], PROB_GRID)))
    # On ED-A both the weight and the cut-off are chosen together.
    w_eda = max(ws, key=lambda w: f2(Y_ED[ED_A], blend(w)["ed"][ED_A] >= tune(Y_ED[ED_A], blend(w)["ed"][ED_A], PROB_GRID)))

    def oof_t(s, grid):
        return tune(Y_TR, s["oof"], grid)

    def eda_t(s, grid):
        return tune(Y_ED[ED_A], s["ed"][ED_A], grid)

    ref = Candidate("R  current: ratio score, cut-off on OOF (Reddit)", ratio, oof_t(ratio, RATIO_GRID), "OOF train")
    cands = [
        ref,
        Candidate("R' ratio score, cut-off on ED-A", ratio, eda_t(ratio, RATIO_GRID), "ED-A"),
        Candidate("H1 distress head on TF-IDF | bge-small, cut-off on OOF", H1, oof_t(H1, PROB_GRID), "OOF train"),
        Candidate("H1' distress head on TF-IDF | bge-small, cut-off on ED-A", H1, eda_t(H1, PROB_GRID), "ED-A"),
        Candidate(f"H2 distress head on bge-small only (C={c_emb:g}), cut-off on OOF", H2, oof_t(H2, PROB_GRID), "OOF train"),
        Candidate(f"H2' distress head on bge-small only (C={c_emb:g}), cut-off on ED-A", H2, eda_t(H2, PROB_GRID), "ED-A"),
        Candidate(f"B  blend {w_oof:g}*H1 + {1 - w_oof:g}*H2, weight and cut-off on OOF", blend(w_oof),
                  oof_t(blend(w_oof), PROB_GRID), "OOF train"),
        Candidate(f"B' blend {w_eda:g}*H1 + {1 - w_eda:g}*H2, weight and cut-off on ED-A", blend(w_eda),
                  eda_t(blend(w_eda), PROB_GRID), "ED-A"),
    ]
    rows = {c.name: c.row() for c in cands}
    print(f"\n{'candidate':<66}{'ED-A F2':>8}{'ED-B P':>8}{'ED-B R':>8}{'ED-B F2':>8}{'AUROC':>7}"
          f"{'GoE P':>7}{'GoE R':>7}{'GoE F2':>7}{'ESC R':>7}")
    for c in cands:
        r = rows[c.name]
        print(f"{c.name:<66}{r['ed_A_f2']:>8.3f}{r['ed_B_precision']:>8.3f}{r['ed_B_recall']:>8.3f}"
              f"{r['ed_B_f2']:>8.3f}{r['ed_B_auroc']:>7.3f}{r['goemotions_dev_precision']:>7.3f}"
              f"{r['goemotions_dev_recall']:>7.3f}{r['goemotions_dev_f2']:>7.3f}{r['esconv_recall']:>7.3f}")

    # The finalist is chosen on ED-A only; then judged once on ED-B and GoEmotions dev.
    fin = max(cands[1:], key=lambda c: rows[c.name]["ed_A_f2"])
    if rows[fin.name]["ed_A_f2"] <= rows[ref.name]["ed_A_f2"]:
        fin = ref
    if fin is ref:
        verdict, t_ed, t_dev = "no candidate beat the current flag on ED-A", None, None
    else:
        t_ed = p1.paired_bootstrap(lambda w, f: p1.fbeta_w(w, Y_ED[ED_B], f, 2),
                                   (fin.flag["ed"][ED_B],), (ref.flag["ed"][ED_B],), len(ED_B))
        t_dev = p1.paired_bootstrap(lambda w, f: p1.fbeta_w(w, Y_DV, f, 2),
                                    (fin.flag["dev"],), (ref.flag["dev"],), len(Y_DV))
        keep = t_ed["p_better"] >= p1.KEEP_IF and t_dev["p_better"] >= 0.05
        verdict = "KEPT" if keep else "dropped"
    print(f"\nFinalist (chosen on ED-A): {fin.name}")
    print(f"  ED-B F2 vs current:          {json.dumps(t_ed)}")
    print(f"  GoEmotions dev F2 vs current: {json.dumps(t_dev)}")
    print(f"  -> {verdict}")

    OUT.write_text(json.dumps({
        "protocol": "finalist chosen on ED dev quarter A; judged once on ED dev quarter B and GoEmotions dev "
                    "by paired bootstrap; keep if ED-B F2 better in >= 95% and GoEmotions dev F2 better in >= 5%",
        "ed_quarters": {"A": len(ED_A), "B": len(ED_B)},
        "embedding_head_C_by_oof_auroc": c_emb, "blend_weight_oof": w_oof, "blend_weight_ed_a": w_eda,
        "candidates": rows, "finalist": fin.name,
        "ed_B_f2_vs_current": t_ed, "goemotions_dev_f2_vs_current": t_dev, "decision": verdict,
    }, indent=2))
    print(f"\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
