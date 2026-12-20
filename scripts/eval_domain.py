"""Score the trained model on the therapy-style evaluation sets.

  python scripts/eval_domain.py              # dev half: use this to compare ideas
  python scripts/eval_domain.py --split test # locked half: only for a release, never to choose

Nothing here trains or tunes anything. Results go to results/domain_eval_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sessionlens.api import MODEL_PATH  # noqa: E402
from sessionlens.domain_data import (load_annomi_labelled, load_empathetic,  # noqa: E402
                                     load_esconv)
from sessionlens.model import EmotionModel  # noqa: E402
from sessionlens.session import analyze  # noqa: E402

r = lambda x: round(float(x), 4)  # noqa: E731


def binary_report(model: EmotionModel, texts: list[str], y: list[int]) -> dict:
    pred = model.predict_distress(texts)
    score = model.distress_proba(texts)
    return {"n": len(y), "positives": int(sum(y)),
            "precision": r(precision_score(y, pred, zero_division=0)),
            "recall": r(recall_score(y, pred, zero_division=0)),
            "f1": r(f1_score(y, pred, zero_division=0)),
            "auroc": r(roc_auc_score(y, score)) if 0 < sum(y) < len(y) else None}


def empathetic(model: EmotionModel, split: str) -> dict:
    texts, y, emos = load_empathetic(split)
    out = binary_report(model, texts, y)
    pred = model.predict_distress(texts)
    # Per-emotion flag rate: recall for distress emotions, false-alarm rate for the others.
    tot, hit = Counter(emos), Counter(e for e, p in zip(emos, pred) if p)
    out["flag_rate_by_emotion"] = {e: r(hit[e] / tot[e]) for e in sorted(tot, key=lambda e: -hit[e] / tot[e])}
    return out


def esconv(model: EmotionModel, split: str) -> dict:
    chats = load_esconv(split)
    distress_chats = [c for c in chats if c.is_distress]
    situ_pred = model.predict_distress([c.situation for c in distress_chats])

    any_flag, model_drop, user_drop, agree = [], [], [], Counter()
    for c in chats:
        rep = analyze(c.transcript, model, client="Seeker")
        tr = rep["distress_trend"]
        if c.is_distress:
            any_flag.append(bool(rep["flagged_turns"]))
        model_drop.append(tr["first_half"] - tr["second_half"])
        user_drop.append(c.initial_intensity - c.final_intensity)
        user_dir = "eased" if c.final_intensity < c.initial_intensity else \
                   "rose" if c.final_intensity > c.initial_intensity else "steady"
        agree[(user_dir, tr["direction"])] += 1

    eased = [k for k in agree if k[0] == "eased"]
    n_eased = sum(agree[k] for k in eased)
    rho = spearmanr(user_drop, model_drop)
    return {
        "n_chats": len(chats), "n_distress_chats": len(distress_chats),
        "recall_on_situation_text": r(np.mean(situ_pred)),
        "recall_any_seeker_turn_flagged": r(np.mean(any_flag)),
        "trend": {
            "seeker_reported_eased_share": r(n_eased / len(chats)),
            "model_says_eased_when_seeker_eased": r(agree[("eased", "eased")] / max(1, n_eased)),
            "spearman_intensity_drop_vs_model_drop": r(rho.statistic),
            "spearman_p_value": float(f"{rho.pvalue:.2g}"),
            "direction_table_seeker_vs_model": {f"{u}->{m}": n for (u, m), n in sorted(agree.items())},
        },
    }


def annomi(model: EmotionModel, split: str) -> dict:
    texts, y = load_annomi_labelled(split)
    if not texts:
        return {"note": "no labels yet: run scripts/label_annomi.py"}
    return binary_report(model, texts, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    a = ap.parse_args()
    model = EmotionModel.load(MODEL_PATH)
    res = {"split": a.split,
           "empathetic_dialogues": empathetic(model, a.split),
           "esconv": esconv(model, a.split),
           "annomi_hand_labelled": annomi(model, a.split)}
    out = ROOT / "results" / f"domain_eval_{a.split}.json"
    out.write_text(json.dumps(res, indent=2))

    ed, es, am = res["empathetic_dialogues"], res["esconv"], res["annomi_hand_labelled"]
    print(f"\nDistress on therapy-style data ({a.split} half)\n")
    print(f"{'set':<34}{'n':>6}{'prec':>8}{'recall':>8}{'F1':>8}{'AUROC':>8}")
    print(f"{'EmpatheticDialogues opening line':<34}{ed['n']:>6}{ed['precision']:>8.3f}{ed['recall']:>8.3f}"
          f"{ed['f1']:>8.3f}{ed['auroc']:>8.3f}")
    if "n" in am:
        print(f"{'AnnoMI client turns (hand labels)':<34}{am['n']:>6}{am['precision']:>8.3f}{am['recall']:>8.3f}"
              f"{am['f1']:>8.3f}{(am['auroc'] or float('nan')):>8.3f}")
    else:
        print(f"{'AnnoMI client turns (hand labels)':<34}  {am['note']}")
    print(f"\nESConv ({es['n_distress_chats']} distress chats): recall on situation text "
          f"{es['recall_on_situation_text']:.3f}, any seeker turn flagged {es['recall_any_seeker_turn_flagged']:.3f}")
    t = es["trend"]
    print(f"ESConv trend: seeker felt better in {t['seeker_reported_eased_share']:.0%} of chats; model said "
          f"'eased' in {t['model_says_eased_when_seeker_eased']:.0%} of those; Spearman "
          f"{t['spearman_intensity_drop_vs_model_drop']:.3f} (p={t['spearman_p_value']})")
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
