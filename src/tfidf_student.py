"""Élève TF-IDF entraîné de zéro : TF-IDF mots + caractères (+ 14 variables tabulaires) → Ridge (V, A).

Aucun modèle pré-entraîné : le vocabulaire et les poids sont appris sur le **train** seulement (règle du 28/11),
puis appliqués au test et au contrôle du code. CPU seulement, rapide en prédiction (10 000 lignes en quelques s).

Représentation :
- mots 1-2 grammes (jetons = mots + « ! ? … », car la ponctuation expressive porte de l'arousal en France),
  300 000 au plus, min_df 3 ; caractères 2-5 dans les mots (char_wb), 300 000 au plus, min_df 5 : robustes aux
  fautes, aux flexions françaises et aux mots jamais vus ; tf sous-linéaire, float32, matrices creuses ;
- variables tabulaires (src/tabular.py) standardisées + indicateur « variables absentes », masquées sur 20 %
  des exemples à l'entraînement.
Modèle : Ridge multi-sortie sur la pseudo-note centrée, solveur lsqr (rapide sur matrices creuses), alpha = 1
(retenu au benchmark de l'étape 3a sur le train : plateau entre 0,5 et 2).
Pourquoi pas de découpage en morceaux ici : l'élève apprend directement la note du texte entier, qui est
déjà la moyenne pondérée des morceaux (pseudo-note) ; le TF-IDF sous-linéaire normalisé par texte s'en
approche naturellement.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .tabular import TabularFeatures, mask_rows


def make_vectorizers(word_max: int = 300_000, char_max: int = 300_000):
    from sklearn.feature_extraction.text import TfidfVectorizer

    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=word_max,
                           sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b|[!?…]")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=char_max,
                           sublinear_tf=True, dtype=np.float32)
    return word, char


class TfidfStudent:
    """Élève TF-IDF + Ridge. fit() une fois sur le train ; save()/load() (joblib) ; predict_df() partout."""

    kind = "tfidf"

    def __init__(self, word_max: int = 300_000, char_max: int = 300_000, alpha: float = 1.0):
        self.word_max, self.char_max, self.alpha = word_max, char_max, alpha
        self.word = self.char = self.ridge = None
        self.tab = TabularFeatures()
        self.ymu = np.zeros(2)
        self.meta: dict = {}

    # --- représentation -------------------------------------------------------------------------------------
    def _text_matrix(self, texts: list[str], workers: int = 1, block: int = 20_000):
        def one(t):
            return sp.hstack([self.word.transform(t), self.char.transform(t)], format="csr")
        if workers <= 1 or len(texts) <= block:
            return one(texts)
        import joblib

        parts = joblib.Parallel(n_jobs=workers)(joblib.delayed(one)(texts[i:i + block])
                                                for i in range(0, len(texts), block))
        return sp.vstack(parts, format="csr")

    def _design(self, Xt, df: pd.DataFrame, train_mask: float = 0.0, seed: int = 0):
        """Matrice complète [TF-IDF | variables standardisées | indicateur] et infos sur les absences."""
        info = {"missing_columns": [], "text_only_rows": 0}
        if not self.tab.columns:
            return Xt, info
        X, M, missing = self.tab.transform(df)
        if train_mask > 0:
            X, M = mask_rows(X, M, train_mask, seed)
        info.update(missing_columns=missing, text_only_rows=int(M.sum()))
        dense = sp.csr_matrix(np.hstack([X, M[:, None]]).astype(np.float32))
        return sp.hstack([Xt, dense], format="csr"), info

    # --- apprentissage --------------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame, y: pd.DataFrame, tab: TabularFeatures | None = None, mask_prob: float = 0.2,
            seed: int = 0, teacher: str = "?", workers: int = 1, log=print) -> dict:
        from sklearn.linear_model import Ridge

        t0 = time.time()
        self.tab = tab or TabularFeatures()
        self.word, self.char = make_vectorizers(self.word_max, self.char_max)
        texts = df["clean_text"].tolist()
        Xw = self.word.fit_transform(texts)
        Xc = self.char.fit_transform(texts)
        t_vec = time.time() - t0
        X, info = self._design(sp.hstack([Xw, Xc], format="csr"), df, mask_prob, seed)
        del Xw, Xc
        Y = y[["V", "A"]].to_numpy(np.float64)
        self.ymu = Y.mean(0)
        self.ridge = Ridge(alpha=self.alpha, solver="lsqr", fit_intercept=False, tol=1e-4).fit(X, Y - self.ymu)
        st = {"n_texts": len(df), "n_features": int(X.shape[1]), "nnz": int(X.nnz), "seconds_vectorize": t_vec,
              "seconds_total": time.time() - t0, "masked_rows": info["text_only_rows"]}
        self.meta = {"kind": self.kind, "teacher": teacher, "alpha": self.alpha, "word_max": self.word_max,
                     "char_max": self.char_max, "tab": self.tab.as_dict() if self.tab.columns else None,
                     "mask_prob": mask_prob, "train": st, "calibration": None}
        log(f"[tfidf] {len(df):,} textes, {X.shape[1]:,} variables, {X.nnz:,} non-nuls : "
            f"{st['seconds_total']:.0f} s (vectorisation {t_vec:.0f} s)")
        return st

    # --- prédiction -----------------------------------------------------------------------------------------
    def predict_df(self, df: pd.DataFrame, workers: int = 1, log=print) -> tuple[pd.DataFrame, dict]:
        t0 = time.time()
        Xt = self._text_matrix(df["clean_text"].fillna("").astype(str).tolist(), workers)
        X, info = self._design(Xt, df)
        if info["missing_columns"]:
            log(f"[schéma] {len(info['missing_columns'])} variable(s) tabulaire(s) absente(s) "
                f"({', '.join(info['missing_columns'][:5])}{'…' if len(info['missing_columns']) > 5 else ''}) : "
                "MODE TEXTE SEUL pour toutes les lignes")
        elif info["text_only_rows"]:
            log(f"[schéma] {info['text_only_rows']} ligne(s) avec valeurs manquantes : texte seul pour ces lignes")
        p = self.ridge.predict(X) + self.ymu
        out = pd.DataFrame({"id": df["id"].values, "V": p[:, 0], "A": p[:, 1]})
        cal = self.meta.get("calibration")
        if cal:   # p = m + λ·(u − ū), ū fixé une fois (moyenne de l'élève sur le test complet)
            for d in ("V", "A"):
                out[d] = cal[d]["m"] + cal[d]["lambda"] * (out[d] - cal[d]["u_ref"])
        info["inference_seconds"] = time.time() - t0
        return out, info

    # --- sauvegarde -----------------------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"word": self.word, "char": self.char, "ridge": self.ridge, "ymu": self.ymu,
                     "meta": self.meta}, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "TfidfStudent":
        import joblib

        obj = joblib.load(path)
        m = obj["meta"]
        s = cls(m["word_max"], m["char_max"], m["alpha"])
        s.word, s.char, s.ridge, s.ymu, s.meta = obj["word"], obj["char"], obj["ridge"], obj["ymu"], m
        if m.get("tab"):
            t = m["tab"]
            s.tab = TabularFeatures(t["columns"], t["mu"], t["sd"])
        return s
