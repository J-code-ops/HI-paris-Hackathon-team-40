"""Variables tabulaires de la tête des élèves et vérification du schéma d'entrée (contrôle du code).

Décisions du 28/11 (CLAUDE.md) : la tête n'utilise que des variables des familles A, F, G du dictionnaire,
**ni nrc_* ni ctx_*** (sinon l'élève recopierait T0, qui fait partie de sa pseudo-note) ; doublon
ctx_high_arousal_fraction retiré. 14 variables, standardisées une fois sur le train.
Robustesse (ex. un corpus allemand sans les variables fournies) — `check_schema` :
- `clean_text` absent → on accepte `text` à la place, sinon erreur explicite (le texte est indispensable) ;
- `id` absent → créé (0, 1, 2, …) et signalé ;
- `source` absente → "inconnue" et signalé ;
- une des variables tabulaires absente → **mode texte seul** pour toutes les lignes, signalé ;
  valeur manquante (NaN) dans une ligne → cette ligne passe en texte seul.
Le mode texte seul est appris à l'entraînement par masquage aléatoire de 20 % des exemples (indicateur 1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ALLOWED_FAMILIES = ("A", "F", "G")
DUPLICATES = {"ctx_high_arousal_fraction"}          # doublon exact de nrc_A_fraction_above_060 (étape 2)


class TabularFeatures:
    """Variables tabulaires de la tête : choix (familles A, F, G), standardisation, masquage.

    select() : classement par |corrélation| avec la pseudo-note (max sur V et A) sur un échantillon du train,
    en écartant une variable trop corrélée (|r| > 0,8) à une variable déjà retenue ; k variables gardées.
    Pourquoi une sélection simple : la tête est linéaire, 14 variables suffisent à apporter longueur,
    ponctuation, pronoms, modalité… ; l'essentiel du signal doit venir du texte.
    fit() / transform() : moyenne et écart-type appris une fois (sauvegardés avec le modèle).
    """

    def __init__(self, columns: list[str] | None = None, mu=None, sd=None):
        self.columns = columns or []
        self.mu = None if mu is None else np.asarray(mu, np.float64)
        self.sd = None if sd is None else np.asarray(sd, np.float64)

    @staticmethod
    def allowed_columns(dictionary_xlsx: Path, available: list[str]) -> list[str]:
        d = pd.read_excel(dictionary_xlsx, sheet_name="English")
        ok = d[d["Family"].isin(ALLOWED_FAMILIES)]["Exact column"].tolist()
        return [c for c in ok if c in available and c not in DUPLICATES
                and not c.startswith(("nrc_", "ctx_"))]

    def select(self, df: pd.DataFrame, y: pd.DataFrame, candidates: list[str], k: int = 14,
               max_inter: float = 0.8) -> "TabularFeatures":
        X = df[candidates].astype(np.float64)
        score = pd.concat([X.corrwith(y["V"]).abs(), X.corrwith(y["A"]).abs()], axis=1).max(axis=1)
        chosen = []
        for c in score.sort_values(ascending=False).index:
            if X[c].std() == 0:
                continue
            if all(abs(np.corrcoef(X[c], X[o])[0, 1]) <= max_inter for o in chosen):
                chosen.append(c)
            if len(chosen) == k:
                break
        self.columns = chosen
        self.selection_scores = score[chosen].round(4).to_dict()
        return self

    def fit(self, df: pd.DataFrame) -> "TabularFeatures":
        X = df[self.columns].to_numpy(np.float64)
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """(X standardisé, indicateur d'absence par ligne, colonnes manquantes). Absent → 0 et indicateur 1."""
        missing_cols = [c for c in self.columns if c not in df.columns]
        n = len(df)
        if missing_cols:
            return np.zeros((n, len(self.columns)), np.float32), np.ones(n, np.float32), missing_cols
        X = (df[self.columns].to_numpy(np.float64) - self.mu) / self.sd
        bad = ~np.isfinite(X).all(1)
        X[bad] = 0.0
        return X.astype(np.float32), bad.astype(np.float32), []

    def as_dict(self) -> dict:
        return {"columns": self.columns, "mu": self.mu.tolist(), "sd": self.sd.tolist()}


def check_schema(df: pd.DataFrame, log=print) -> tuple[pd.DataFrame, list[str]]:
    """Vérifie et répare le schéma d'entrée ; renvoie (df, liste des avertissements)."""
    warnings = []
    df = df.copy()
    if "clean_text" not in df.columns:
        if "text" in df.columns:
            df["clean_text"] = df["text"]
            warnings.append("colonne clean_text absente : colonne text utilisée")
        else:
            raise ValueError("colonne clean_text (ou text) absente : impossible de prédire sans le texte")
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    if "id" not in df.columns:
        df.insert(0, "id", np.arange(len(df), dtype=np.int64))
        warnings.append(f"colonne id absente : id créés de 0 à {len(df) - 1}")
    if "source" not in df.columns:
        df["source"] = "inconnue"
        warnings.append('colonne source absente : source = "inconnue"')
    for w in warnings:
        log(f"[schéma] {w}")
    return df, warnings


def mask_rows(X: np.ndarray, M: np.ndarray, prob: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Masquage d'entraînement : une part `prob` des lignes passe en « variables absentes » (X = 0, indicateur 1).

    Pourquoi : à l'inférence, un fichier sans les variables fournies (autre pays, autre format) doit rester
    prédictible ; l'élève apprend ainsi les deux régimes, avec et sans variables, dans un seul modèle.
    """
    rng = np.random.default_rng(seed)
    hide = rng.random(len(X)) < prob
    X, M = X.copy(), M.copy()
    X[hide] = 0.0
    M[hide] = 1.0
    return X, M
