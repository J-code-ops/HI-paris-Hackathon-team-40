"""Métriques d'évaluation.

**Métrique officielle (confirmée le 28/11) : le CCC de Lin**, séparément pour V et A :
    CCC(y, p) = 2·Cov(y, p) / (Var y + Var p + (ȳ − p̄)²).
Pour p = m + λ·u : CCC = 2λκ / (τ² + λ²ν + (ȳ − m)²), maximal en m = ȳ, λ = τ/√ν, où il vaut ρ = corr(y, u).
Donc : (1) le critère de choix entre candidats est la **corrélation** ; (2) la prédiction finale doit avoir la
moyenne et l'écart-type de la cible (pas de rétrécissement) ; une erreur d'échelle c coûte 2c/(1+c²).
Aussi calculés : r2_sse = 1 − SSE/SST et corr2 (historique, avant que la métrique soit connue).
Variances « de population » (ddof = 0) partout, comme la formule de Lin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def r2_sse(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def corr2(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    return float(np.corrcoef(y, p)[0, 1] ** 2)


def pearson(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    return float(np.corrcoef(y, p)[0, 1])


def ccc(y: np.ndarray, p: np.ndarray) -> float:
    """Coefficient de concordance de Lin (1989), variances et covariance de population."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    return float(2 * cov / (y.var() + p.var() + (y.mean() - p.mean()) ** 2))


def report(y: pd.DataFrame, p: pd.DataFrame, source: np.ndarray, dims=("V", "A")) -> pd.DataFrame:
    """Tableau CCC, corrélation et R² (deux formules), global et par chambre, pour chaque dimension."""
    rows = []
    groups = [("TOUTES", np.ones(len(source), bool))] + [(s, source == s) for s in sorted(set(source))]
    for name, m in groups:
        for d in dims:
            yt, pt = y[d].to_numpy()[m], p[d].to_numpy()[m]
            rows.append({"source": name, "dim": d, "n": int(m.sum()),
                         "ccc": ccc(yt, pt), "corr": pearson(yt, pt),
                         "r2_sse": r2_sse(yt, pt), "corr2": corr2(yt, pt),
                         "std_ratio": float(np.std(pt) / np.std(yt))})
    return pd.DataFrame(rows)
