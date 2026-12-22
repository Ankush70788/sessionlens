"""Multi-label emotion classifier: TF-IDF features + one-vs-rest linear models,
with per-label decision thresholds tuned on the dev split."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier

from .data import DISTRESS, EMOTIONS, to_distress

_NAME = re.compile(r"\[NAME\]|\[RELIGION\]")
_URL = re.compile(r"https?://\S+")


def normalize(text: str) -> str:
    text = _URL.sub(" url ", text)
    text = _NAME.sub(" person ", text)
    return text.lower()


_NEG_CUE = re.compile(r"\b(?:not|no|never|cannot|nothing|nobody|none|nor|neither|without|hardly|barely)\b"
                      r"|n't\b")
_CLAUSE_END = re.compile(r"([.,!?;:])")
_WORD = re.compile(r"\b(\w+)\b")


def mark_negation(text: str) -> str:
    """Suffix words after a negation cue with _neg, up to the end of the clause:
    "i'm not happy, really" -> "i'm not happy_neg, really". Lets the word model tell
    "happy" from "not happy". Expects normalized (lowercased) text."""
    parts = _CLAUSE_END.split(text)
    for i, part in enumerate(parts):
        m = _NEG_CUE.search(part)
        if m:
            parts[i] = part[:m.end()] + _WORD.sub(r"\1_neg", part[m.end():])
    return "".join(parts)


@dataclass
class Config:
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] | None = None
    min_df: int = 2
    max_features_word: int | None = 200_000
    max_features_char: int | None = 300_000
    C: float = 4.0
    class_weight: str | None = None
    tune_thresholds: bool = False
    sublinear_tf: bool = True
    distress_head: bool = False
    negation: bool = False  # mark words after "not", "never", ... (word features only)
    # Where per-label thresholds are tuned: "dev" (the given dev split) or "oof" (5-fold
    # out-of-fold predictions on the training data: ~8x more examples, no dev split needed).
    threshold_source: str = "dev"
    # How a turn is flagged as distress:
    #   "any_label": a distress emotion is among the predicted labels (original rule)
    #   "ratio": max over distress emotions of probability / that emotion's threshold, with
    #            one cut-off tuned for F-beta (distress_beta=2 favours recall)
    distress_mode: str = "any_label"
    distress_beta: float = 1.0
    # Optional sentence-embedding model (Hugging Face id), appended to the TF-IDF features as
    # embed_alpha * embedding. Gives the linear model meaning, not just words (Phase 2).
    embedder: str | None = None
    embed_alpha: float = 1.0


_D_IDX = [EMOTIONS.index(e) for e in DISTRESS]
_RATIO_GRID = np.round(np.arange(0.05, 3.0, 0.01), 2)


@dataclass
class EmotionModel:
    cfg: Config = field(default_factory=Config)

    def _opt(self, name, default):
        # Models saved before an option existed have no such field: fall back to the old behaviour.
        return getattr(self.cfg, name, default)

    def __getstate__(self):
        # The embedding network is not pickled: it is re-loaded from the Hugging Face cache by name.
        state = self.__dict__.copy()
        state.pop("_encoder", None)
        return state

    def _embed(self, texts) -> np.ndarray:
        """Unit-length sentence embeddings of the RAW texts (the embedder has its own tokenizer).
        Device: SESSIONLENS_DEVICE (e.g. "mps" or "cuda" to train faster), default "cpu"."""
        if getattr(self, "_encoder", None) is None:
            from sentence_transformers import SentenceTransformer  # heavy import: only when needed
            device = os.environ.get("SESSIONLENS_DEVICE", "cpu")
            try:
                # Use the local Hugging Face cache without contacting the Hub (no network call,
                # nothing leaves the machine once the model has been downloaded).
                self._encoder = SentenceTransformer(self.cfg.embedder, device=device, local_files_only=True)
            except Exception:  # first use on this machine: download it (~130 MB) once
                self._encoder = SentenceTransformer(self.cfg.embedder, device=device)
        return self._encoder.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                    show_progress_bar=False).astype(np.float32)

    def _feats(self, texts, fit=False):
        raw = list(texts)
        texts = [normalize(t) for t in raw]
        if fit:
            self.word_vec = TfidfVectorizer(ngram_range=self.cfg.word_ngrams, min_df=self.cfg.min_df,
                                            max_features=self.cfg.max_features_word,
                                            sublinear_tf=self.cfg.sublinear_tf,
                                            token_pattern=r"(?u)\b\w+\b|[!?]")
            mats = [self.word_vec.fit_transform(self._word_texts(texts))]
            self.char_vec = None
            if self.cfg.char_ngrams:
                self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=self.cfg.char_ngrams,
                                                min_df=self.cfg.min_df,
                                                max_features=self.cfg.max_features_char,
                                                sublinear_tf=self.cfg.sublinear_tf)
                mats.append(self.char_vec.fit_transform(texts))
        else:
            mats = [self.word_vec.transform(self._word_texts(texts))]
            if self.char_vec is not None:
                mats.append(self.char_vec.transform(texts))
        if self._opt("embedder", None):
            mats.append(sparse.csr_matrix(self._opt("embed_alpha", 1.0) * self._embed(raw)))
        X = sparse.hstack(mats).tocsr()
        X.sum_duplicates()
        X.sort_indices()
        return X

    def _word_texts(self, texts):
        return [mark_negation(t) for t in texts] if self._opt("negation", False) else texts

    def _new_clf(self):
        base = LogisticRegression(C=self.cfg.C, max_iter=2000, solver="liblinear",
                                  class_weight=self.cfg.class_weight)
        return OneVsRestClassifier(base, n_jobs=-1)

    def _oof_proba(self, X, y, folds: int = 5) -> np.ndarray:
        oof = np.zeros(y.shape, dtype=float)
        for a, b in KFold(folds, shuffle=True, random_state=0).split(X):
            oof[b] = self._new_clf().fit(X[a], y[a]).predict_proba(X[b])
        return oof

    def fit(self, texts, y, dev_texts=None, dev_y=None):
        X = self._feats(texts, fit=True)
        self.clf = self._new_clf().fit(X, y)
        self.thresholds = np.full(y.shape[1], 0.5)
        tune_p, tune_y = None, None
        if self.cfg.tune_thresholds:
            if self._opt("threshold_source", "dev") == "oof":
                tune_p, tune_y = self._oof_proba(X, y), y
            else:
                assert dev_texts is not None, "threshold tuning needs a dev split"
                tune_p, tune_y = self.predict_proba(dev_texts), dev_y
            self.thresholds = tune_thresholds(tune_y, tune_p)
        self.distress_clf, self.distress_threshold = None, 0.5
        if self._opt("distress_mode", "any_label") == "ratio":
            assert tune_p is not None, "distress_mode='ratio' needs tuned thresholds"
            self.distress_threshold = float(tune_thresholds(
                to_distress(tune_y)[:, None], self._ratio(tune_p)[:, None], grid=_RATIO_GRID,
                beta=self._opt("distress_beta", 1.0))[0])
        if self.cfg.distress_head:
            # Dedicated binary head: "does this utterance show any distress emotion?"
            self.distress_clf = LogisticRegression(C=self.cfg.C, max_iter=2000, solver="liblinear",
                                                   class_weight="balanced").fit(X, to_distress(y))
            if dev_texts is not None:
                pd_ = self.distress_clf.predict_proba(self._feats(dev_texts))[:, 1]
                self.distress_threshold = float(tune_thresholds(to_distress(dev_y)[:, None],
                                                                pd_[:, None])[0])
        return self

    def _ratio(self, p: np.ndarray) -> np.ndarray:
        """How far the strongest distress emotion is above its own cut-off (1.0 = at the cut-off).
        Rare emotions with low cut-offs (grief) then count as much as common ones (sadness)."""
        return (p[:, _D_IDX] / self.thresholds[_D_IDX]).max(1)

    def _labels(self, p: np.ndarray) -> np.ndarray:
        pred = (p >= self.thresholds).astype(np.int8)
        # GoEmotions guarantees >=1 label per example: fall back to the top-scoring label.
        empty = pred.sum(1) == 0
        pred[empty, p[empty].argmax(1)] = 1
        return pred

    def scores(self, texts) -> dict[str, np.ndarray]:
        """Everything for a batch of texts from ONE feature pass:
        proba (n, 28), labels (n, 28) 0/1, distress (n,) score in 0-1, flag (n,) 0/1.

        In "ratio" mode the distress score is z / (1 + z), z = ratio / tuned cut-off, so a turn is
        flagged exactly when its score is >= 0.5. It is a ranking score, not a probability."""
        X = self._feats(texts)
        p = self.clf.predict_proba(X)
        labels = self._labels(p)
        if self.distress_clf is not None:
            d = self.distress_clf.predict_proba(X)[:, 1]
            flag = (d >= self.distress_threshold).astype(np.int8)
        elif self._opt("distress_mode", "any_label") == "ratio":
            z = self._ratio(p) / self.distress_threshold
            d, flag = z / (1 + z), (z >= 1).astype(np.int8)
        else:
            d, flag = p[:, _D_IDX].max(1), to_distress(labels)
        return {"proba": p, "labels": labels, "distress": d, "flag": flag}

    def distress_proba(self, texts) -> np.ndarray:
        """Distress score in 0-1 (see `scores`)."""
        return self.scores(texts)["distress"]

    def predict_distress(self, texts) -> np.ndarray:
        return self.scores(texts)["flag"]

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self._feats(texts))

    def predict(self, texts) -> np.ndarray:
        return self._labels(self.predict_proba(texts))

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "EmotionModel":
        return joblib.load(path)

    @property
    def labels(self):
        return EMOTIONS


def tune_thresholds(y: np.ndarray, p: np.ndarray, grid=np.arange(0.05, 0.91, 0.01),
                    beta: float = 1.0) -> np.ndarray:
    """Pick, for each label independently, the threshold that maximises its F-beta on held-out
    data (beta=1: F1; beta=2: recall counts twice as much as precision)."""
    y = np.asarray(y, dtype=bool)
    th = np.empty(y.shape[1])
    b2 = beta * beta
    for j in range(y.shape[1]):
        above = p[:, j][:, None] >= grid[None, :]          # (n, len(grid))
        tp = (above & y[:, j][:, None]).sum(0)
        fp = above.sum(0) - tp
        fn = y[:, j].sum() - tp
        denom = (1 + b2) * tp + b2 * fn + fp
        score = np.divide((1 + b2) * tp, denom, out=np.zeros(len(grid)), where=denom > 0)
        th[j] = grid[int(np.argmax(score))]
    return th
