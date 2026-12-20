"""Phase 1 experiments: cheap improvements to the same TF-IDF + logistic-regression model.

Protocol
- Choices are judged on the FULL GoEmotions dev split (5,426) and the therapy-style DEV halves
  (EmpatheticDialogues, ESConv). No test split is touched here.
- Thresholds, per-label C and the stacker are fitted on 5-fold out-of-fold (OOF) predictions on
  train, so dev stays unseen. The v5 baseline (thresholds tuned on dev) is scored by 2-fold
  cross-fitting on dev, averaged over 5 seeds, so it is never scored on data it was tuned on.
- Changes are added one at a time. A change is KEPT only if a paired bootstrap over dev
  (1,000 resamples) finds it better in >= 95% of resamples.

  python scripts/phase1.py        # ~10 min the first time; cached afterwards (data/cache/)

Writes results/phase1.json.
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from joblib import Memory
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sessionlens.data import DISTRESS, EMOTIONS, load_split, to_distress  # noqa: E402
from sessionlens.domain_data import load_empathetic, load_esconv  # noqa: E402
from sessionlens.metrics import evaluate, fbeta_w, macro_f1_w, paired_bootstrap  # noqa: E402
from sessionlens.model import Config, EmotionModel, tune_thresholds  # noqa: E402

mem = Memory(ROOT / "data" / "cache", verbose=0)
OUT = ROOT / "results" / "phase1.json"
D_IDX = [EMOTIONS.index(e) for e in DISTRESS]
KEEP_IF = 0.95  # share of bootstrap resamples in which the change must win

TR_X, TR_Y = load_split("train")
DV_X, DV_Y = load_split("dev")
ED_X, ED_Y, _ = load_empathetic("dev")
ED_Y = np.array(ED_Y)
ES_X = [c.situation for c in load_esconv("dev") if c.is_distress]  # all positive: recall only


# ---------------------------------------------------------------- features and base models
@lru_cache(maxsize=None)
def features(negation: bool, train_on_dev: bool = False):
    m = EmotionModel(Config(char_ngrams=(2, 5), negation=negation))
    fit_x = TR_X + DV_X if train_on_dev else TR_X
    X = m._feats(fit_x, fit=True)
    return X, m._feats(DV_X), m._feats(ED_X), m._feats(ES_X)


def _ovr(C: float):
    return OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000, solver="liblinear"), n_jobs=-1)


@mem.cache
def base_probs(negation: bool, C: float, train_on_dev: bool = False) -> dict:
    """OOF probabilities on the training rows + probabilities of a full-train fit on dev/ED/ES."""
    X, Xd, Xe, Xs = features(negation, train_on_dev)
    Y = np.vstack([TR_Y, DV_Y]) if train_on_dev else TR_Y
    oof = np.zeros(Y.shape, dtype=float)
    for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
        t = time.time()
        oof[b] = _ovr(C).fit(X[a], Y[a]).predict_proba(X[b])
        print(f"    neg={negation} C={C} dev_in_train={train_on_dev} fold {k + 1}/5 {time.time() - t:.0f}s",
              flush=True)
    full = _ovr(C).fit(X, Y)
    return {"oof": oof, "dev": full.predict_proba(Xd), "ed": full.predict_proba(Xe),
            "es": full.predict_proba(Xs)}


# ---------------------------------------------------------------- decisions
def apply(p: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Same rule as EmotionModel.predict: threshold per label, top label if none passes."""
    pred = (p >= th).astype(np.int8)
    empty = pred.sum(1) == 0
    pred[empty, p[empty].argmax(1)] = 1
    return pred


def best_f1_per_label(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    th = tune_thresholds(y, p)
    pred = p >= th
    tp, fp, fn = (pred & (y == 1)).sum(0), (pred & (y == 0)).sum(0), (~pred & (y == 1)).sum(0)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def crossfit_dev(p_dev: np.ndarray, seed: int) -> np.ndarray:
    """v5 protocol: tune on one half of dev, predict the other, and swap."""
    idx = np.random.default_rng(seed).permutation(len(DV_Y))
    a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
    pred = np.zeros_like(DV_Y)
    pred[b] = apply(p_dev[b], tune_thresholds(DV_Y[a], p_dev[a]))
    pred[a] = apply(p_dev[a], tune_thresholds(DV_Y[b], p_dev[b]))
    return pred


# ---------------------------------------------------------------- one system = probs + decisions
class System:
    """Holds dev/ED/ES label predictions and a distress flag + score for each set."""

    def __init__(self, name, P, th=None, dev_pred=None, distress="any_label", d_beta=1.0):
        self.name, self.P = name, P
        self.dev_pred = dev_pred if dev_pred is not None else apply(P["dev"], th)
        self.th = th if th is not None else tune_thresholds(DV_Y, P["dev"])  # for ED/ES only
        self.distress, self.d_beta = distress, d_beta
        if distress == "any_label":
            # Current rule: flag if any distress emotion is among the predicted labels.
            self.flag = {"dev": to_distress(self.dev_pred), "ed": to_distress(apply(P["ed"], self.th)),
                         "es": to_distress(apply(P["es"], self.th))}
            self.score = {k: P[k][:, D_IDX].max(1) for k in ("dev", "ed", "es")}
        else:
            # Separate distress decision: one score, one threshold tuned on OOF with F-beta.
            s = {k: self._dscore(P[k], th) for k in ("oof", "dev", "ed", "es")}
            grid = np.round(np.arange(0.05, 3.0, 0.01), 2) if distress == "ratio" else np.arange(0.02, 0.9, 0.01)
            t = tune_thresholds(to_distress(self.oof_y)[:, None], s["oof"][:, None], grid=grid, beta=d_beta)[0]
            self.d_threshold = float(t)
            self.flag = {k: (s[k] >= t).astype(np.int8) for k in ("dev", "ed", "es")}
            self.score = s

    oof_y = TR_Y

    def _dscore(self, p, th):
        # "ratio": how far each distress emotion is above its own tuned cut-off (1.0 = at cut-off),
        # so rare emotions with low cut-offs (grief) count as much as common ones (sadness).
        return (p[:, D_IDX] / th[D_IDX]).max(1) if self.distress == "ratio" else p[:, D_IDX].max(1)

    def report(self) -> dict:
        ev = evaluate(DV_Y, self.dev_pred, self.flag["dev"])
        w1 = np.ones(len(DV_Y))
        we = np.ones(len(ED_Y))
        return {
            "dev_macro_f1_28": ev["macro_f1_28"], "dev_macro_f1_ekman": ev["macro_f1_ekman"],
            "dev_distress_precision": ev["distress_precision"], "dev_distress_recall": ev["distress_recall"],
            "dev_distress_f1": ev["distress_f1"],
            "dev_distress_f2": round(fbeta_w(w1, to_distress(DV_Y), self.flag["dev"], 2), 4),
            "ed_precision": round(float(self.flag["ed"][ED_Y == 1].sum() / max(1, self.flag["ed"].sum())), 4),
            "ed_recall": round(float(self.flag["ed"][ED_Y == 1].mean()), 4),
            "ed_f1": round(fbeta_w(we, ED_Y, self.flag["ed"], 1), 4),
            "ed_f2": round(fbeta_w(we, ED_Y, self.flag["ed"], 2), 4),
            "ed_auroc": round(float(roc_auc_score(ED_Y, self.score["ed"])), 4),
            "esconv_recall": round(float(self.flag["es"].mean()), 4),
        }


def oof_system(name, P, **kw):
    return System(name, P, th=tune_thresholds(TR_Y, P["oof"]), **kw)


def compare_labels(new: System, old: System) -> dict:
    return paired_bootstrap(macro_f1_w, (DV_Y, new.dev_pred), (DV_Y, old.dev_pred), len(DV_Y))


def compare_distress(new: System, old: System) -> dict:
    yd = to_distress(DV_Y)
    dev = paired_bootstrap(lambda w, f: fbeta_w(w, yd, f, 2), (new.flag["dev"],), (old.flag["dev"],), len(yd))
    ed = paired_bootstrap(lambda w, f: fbeta_w(w, ED_Y, f, 2), (new.flag["ed"],), (old.flag["ed"],), len(ED_Y))
    return {"dev_distress_f2": dev, "ed_f2": ed}


# ---------------------------------------------------------------- the experiments
def main():
    log, rows = [], {}

    def record(sys_: System, decision: str, test: dict | None = None):
        rows[sys_.name] = {**sys_.report(), "decision": decision, **({"vs_best": test} if test else {})}
        r = rows[sys_.name]
        print(f"\n{sys_.name}\n  macroF1={r['dev_macro_f1_28']:.4f} ekman={r['dev_macro_f1_ekman']:.4f} "
              f"| dev distress P/R/F2={r['dev_distress_precision']:.3f}/{r['dev_distress_recall']:.3f}/"
              f"{r['dev_distress_f2']:.3f} | ED P/R/F2={r['ed_precision']:.3f}/{r['ed_recall']:.3f}/"
              f"{r['ed_f2']:.3f} AUROC={r['ed_auroc']:.3f} | ESConv R={r['esconv_recall']:.3f}"
              f"\n  -> {decision}" + (f"  {json.dumps(test)}" if test else ""), flush=True)

    def judge(new: System, old: System, kind="labels"):
        t = compare_labels(new, old) if kind == "labels" else compare_distress(new, old)
        p = t["p_better"] if kind == "labels" else t["dev_distress_f2"]["p_better"]
        ok = p >= KEEP_IF and (kind == "labels" or t["ed_f2"]["delta"] >= 0)
        return ok, t

    print("Base models (5-fold OOF on train + full-train fit) ...", flush=True)
    P_v5 = base_probs(False, 2.0)

    # E0: v5 as shipped, thresholds tuned on dev (cross-fitted for honest scoring)
    seeds = [crossfit_dev(P_v5["dev"], s) for s in range(5)]
    e0 = System("E0 v5 baseline (thresholds tuned on half of dev)", P_v5, dev_pred=seeds[0])
    record(e0, "baseline")
    rows[e0.name]["dev_macro_f1_28_mean_5_seeds"] = round(float(np.mean(
        [macro_f1_w(np.ones(len(DV_Y)), DV_Y, s) for s in seeds])), 4)
    best, best_P, best_neg = e0, P_v5, False

    # E1: thresholds from OOF predictions on train (43k examples instead of 2.7k)
    e1 = oof_system("E1 thresholds tuned on 5-fold OOF train predictions", P_v5)
    ok, t = judge(e1, best)
    record(e1, "KEPT" if ok else "dropped", t)
    if ok:
        best = e1

    # E2: negation marking
    P_neg = base_probs(True, 2.0)
    e2 = oof_system("E2 + negation marking", P_neg)
    ok, t = judge(e2, best)
    record(e2, "KEPT" if ok else "dropped", t)
    if ok:
        best, best_P, best_neg = e2, P_neg, True

    # E3: a separate C for each emotion, chosen on OOF F1
    Cs = [0.5, 1.0, 2.0, 4.0, 8.0]
    Ps = {C: (best_P if C == 2.0 else base_probs(best_neg, C)) for C in Cs}
    f1_by_c = np.stack([best_f1_per_label(TR_Y, Ps[C]["oof"]) for C in Cs])  # (len(Cs), 28)
    pick = f1_by_c.argmax(0)
    P_c = {k: np.stack([Ps[Cs[pick[j]]][k][:, j] for j in range(28)], 1) for k in ("oof", "dev", "ed", "es")}
    e3 = oof_system("E3 + per-emotion C", P_c)
    ok, t = judge(e3, best)
    record(e3, "KEPT" if ok else "dropped", t)
    rows[e3.name]["chosen_C"] = {EMOTIONS[j]: Cs[pick[j]] for j in range(28)}
    if ok:
        best, best_P = e3, P_c

    # E4: stacking: a second model per emotion that sees all 28 first-stage probabilities
    def logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))
    Z = {k: logit(v) for k, v in best_P.items()}
    s_oof = np.zeros_like(best_P["oof"])
    for a, b in KFold(5, shuffle=True, random_state=1).split(Z["oof"]):
        s_oof[b] = _ovr(1.0).fit(Z["oof"][a], TR_Y[a]).predict_proba(Z["oof"][b])
    stk = _ovr(1.0).fit(Z["oof"], TR_Y)
    P_s = {"oof": s_oof, **{k: stk.predict_proba(Z[k]) for k in ("dev", "ed", "es")}}
    e4 = oof_system("E4 + stacking on the 28 probabilities", P_s)
    ok, t = judge(e4, best)
    record(e4, "KEPT" if ok else "dropped", t)
    if ok:
        best, best_P = e4, P_s

    # E5: separate distress decision (does not change the emotion labels)
    d_best = best
    for mode, beta in [("ratio", 1.0), ("maxprob", 2.0), ("ratio", 2.0)]:
        e5 = oof_system(f"E5 distress flag: {mode} score, threshold tuned for F{beta:g}", best_P,
                        distress=mode, d_beta=beta)
        ok, t = judge(e5, d_best, kind="distress")
        record(e5, "KEPT" if ok else "dropped", t)
        rows[e5.name]["distress_threshold"] = e5.d_threshold
        if ok:
            d_best = e5

    # E6: retrain on train + dev. Dev can no longer score it, so only the therapy-style sets do.
    final_neg = best_neg
    P_td = base_probs(final_neg, 2.0, train_on_dev=True)
    P_t = base_probs(final_neg, 2.0)
    td_y = np.vstack([TR_Y, DV_Y])
    res = {}
    for name, P, oy in [("train only", P_t, TR_Y), ("train + dev", P_td, td_y)]:
        th = tune_thresholds(oy, P["oof"])
        f = to_distress(apply(P["ed"], th))
        res[name] = {"ed_f1": round(fbeta_w(np.ones(len(ED_Y)), ED_Y, f, 1), 4),
                     "ed_recall": round(float(f[ED_Y == 1].mean()), 4),
                     "ed_auroc": round(float(roc_auc_score(ED_Y, P["ed"][:, D_IDX].max(1))), 4)}
    rows["E6 retrain on train + dev (C=2, therapy-style dev only)"] = res
    print("\nE6 train+dev vs train only on EmpatheticDialogues dev:", json.dumps(res), flush=True)

    OUT.write_text(json.dumps({"keep_rule": f"paired bootstrap, new better in >= {KEEP_IF:.0%} of 1000 dev "
                                            "resamples (distress: dev F2, and ED F2 not worse)",
                               "best_labels": best.name, "best_distress": d_best.name,
                               "experiments": rows}, indent=2))
    print(f"\nbest labels: {best.name}\nbest distress: {d_best.name}\nsaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
