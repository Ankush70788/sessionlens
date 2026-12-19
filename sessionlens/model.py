"""Multi-label emotion classifier: TF-IDF features + one-vs-rest linear models,
with per-label decision thresholds tuned on the dev split."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

from .data import EMOTIONS, to_distress

_NAME = re.compile(r"\[NAME\]|\[RELIGION\]")
_URL = re.compile(r"https?://\S+")


def normalize(text: str) -> str:
    text = _URL.sub(" url ", text)
    text = _NAME.sub(" person ", text)
    return text.lower()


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


@dataclass
class EmotionModel:
    cfg: Config = field(default_factory=Config)

    def _feats(self, texts, fit=False):
        texts = [normalize(t) for t in texts]
        if fit:
            self.word_vec = TfidfVectorizer(ngram_range=self.cfg.word_ngrams, min_df=self.cfg.min_df,
                                            max_features=self.cfg.max_features_word,
                                            sublinear_tf=self.cfg.sublinear_tf,
                                            token_pattern=r"(?u)\b\w+\b|[!?]")
            mats = [self.word_vec.fit_transform(texts)]
            self.char_vec = None
            if self.cfg.char_ngrams:
                self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=self.cfg.char_ngrams,
                                                min_df=self.cfg.min_df,
                                                max_features=self.cfg.max_features_char,
                                                sublinear_tf=self.cfg.sublinear_tf)
                mats.append(self.char_vec.fit_transform(texts))
        else:
            mats = [self.word_vec.transform(texts)]
            if self.char_vec is not None:
                mats.append(self.char_vec.transform(texts))
        X = sparse.hstack(mats).tocsr()
        X.sum_duplicates()
        X.sort_indices()
        return X

    def fit(self, texts, y, dev_texts=None, dev_y=None):
        X = self._feats(texts, fit=True)
        base = LogisticRegression(C=self.cfg.C, max_iter=2000, solver="liblinear",
                                  class_weight=self.cfg.class_weight)
        self.clf = OneVsRestClassifier(base, n_jobs=-1).fit(X, y)
        self.thresholds = np.full(y.shape[1], 0.5)
        if self.cfg.tune_thresholds:
            assert dev_texts is not None, "threshold tuning needs a dev split"
            self.thresholds = tune_thresholds(dev_y, self.predict_proba(dev_texts))
        self.distress_clf, self.distress_threshold = None, 0.5
        if self.cfg.distress_head:
            # Dedicated binary head: "does this utterance show any distress emotion?"
            self.distress_clf = LogisticRegression(C=self.cfg.C, max_iter=2000, solver="liblinear",
                                                   class_weight="balanced").fit(X, to_distress(y))
            if dev_texts is not None:
                pd_ = self.distress_clf.predict_proba(self._feats(dev_texts))[:, 1]
                self.distress_threshold = float(tune_thresholds(to_distress(dev_y)[:, None],
                                                                pd_[:, None])[0])
        return self

    def distress_proba(self, texts) -> np.ndarray:
        if self.distress_clf is None:
            p = self.predict_proba(texts)
            idx = [EMOTIONS.index(e) for e in ("fear", "nervousness", "sadness", "grief",
                                               "remorse", "disappointment", "embarrassment")]
            return p[:, idx].max(1)
        return self.distress_clf.predict_proba(self._feats(texts))[:, 1]

    def predict_distress(self, texts) -> np.ndarray:
        if self.distress_clf is None:
            return to_distress(self.predict(texts))
        return (self.distress_proba(texts) >= self.distress_threshold).astype(np.int8)

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self._feats(texts))

    def predict(self, texts) -> np.ndarray:
        p = self.predict_proba(texts)
        pred = (p >= self.thresholds).astype(np.int8)
        # GoEmotions guarantees >=1 label per example: fall back to the top-scoring label.
        empty = pred.sum(1) == 0
        pred[empty, p[empty].argmax(1)] = 1
        return pred

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "EmotionModel":
        return joblib.load(path)

    @property
    def labels(self):
        return EMOTIONS


def tune_thresholds(y: np.ndarray, p: np.ndarray, grid=np.arange(0.05, 0.91, 0.01)) -> np.ndarray:
    """Pick, for each label independently, the threshold that maximises its F1 on held-out data."""
    th = np.empty(y.shape[1])
    for j in range(y.shape[1]):
        scores = [f1_score(y[:, j], p[:, j] >= t, zero_division=0) for t in grid]
        th[j] = grid[int(np.argmax(scores))]
    return th
