"""Combinaison des professeurs sans étiquette : modèle à un facteur.

Modèle : chaque professeur standardisé z_j = λ_j · F + e_j, avec F la « vraie » note latente (variance 1) et
des erreurs e_j indépendantes de variance ψ_j. Hypothèse clé : les erreurs des professeurs sont
**indépendantes** — d'où le choix de professeurs de familles différentes (lexique NRC, modèle entraîné sur
des notes humaines EmoBank, LLM) et l'exclusion de T4 (r = 0,98 avec T0, mêmes erreurs).

Quantités rapportées :
- fiabilité d'un professeur ρ²_j = λ_j² / (λ_j² + ψ_j) : part de sa variance due au facteur commun, soit le
  R² qu'il obtiendrait contre F (si F est bien la cible) ;
- poids w_j ∝ λ_j / ψ_j (score de Bartlett) : un professeur compte d'autant plus qu'il est corrélé au facteur
  et peu bruité ;
- fiabilité de la combinaison ρ²_C = S / (1 + S), S = Σ λ_j² / ψ_j : R² attendu de la pseudo-note contre F.

Limite : avec 3 professeurs, le modèle est juste identifié (6 covariances, 6 paramètres) : λ_1² = r12·r13/r23.
Il ne peut pas être testé, seulement estimé ; un ψ_j proche de 0 (cas de Heywood) donnerait un poids infini,
on le borne donc à PSI_MIN. Toute corrélation d'erreurs entre professeurs gonfle les λ correspondants.
Calculs en float64.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import FactorAnalysis

PSI_MIN = 0.02


@dataclass
class OneFactor:
    names: list[str]
    mu: np.ndarray
    sd: np.ndarray
    loadings: np.ndarray
    psi: np.ndarray

    @property
    def rho2(self) -> np.ndarray:
        return self.loadings ** 2 / (self.loadings ** 2 + self.psi)

    @property
    def weights(self) -> np.ndarray:
        """Poids de Bartlett normalisés à une somme de 1 (lecture plus simple)."""
        w = self.loadings / self.psi
        return w / w.sum()

    @property
    def composite_rho2(self) -> float:
        s = float(np.sum(self.loadings ** 2 / self.psi))
        return s / (1 + s)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Score factoriel (Bartlett) des lignes de X (colonnes dans l'ordre de `names`), en unités de F."""
        z = (np.asarray(X, np.float64) - self.mu) / self.sd
        w = self.loadings / self.psi
        return z @ w / np.sum(self.loadings * w)

    def as_dict(self) -> dict:
        return {"names": self.names, "loadings": self.loadings.tolist(), "psi": self.psi.tolist(),
                "rho2": self.rho2.tolist(), "weights": self.weights.tolist(),
                "composite_rho2": self.composite_rho2, "mu": self.mu.tolist(), "sd": self.sd.tolist()}


def fit_one_factor(X: np.ndarray, names: list[str], seed: int = 0) -> OneFactor:
    """Ajuste le modèle à un facteur sur les colonnes standardisées de X (float64)."""
    X = np.asarray(X, np.float64)
    mu, sd = X.mean(0), X.std(0)
    z = (X - mu) / sd
    fa = FactorAnalysis(n_components=1, random_state=seed, tol=1e-6, max_iter=5000).fit(z)
    lam = fa.components_[0].copy()
    if lam.sum() < 0:                 # signe arbitraire : on oriente le facteur dans le sens des professeurs
        lam = -lam
    psi = np.maximum(fa.noise_variance_, PSI_MIN)
    return OneFactor(names, mu, sd, lam, psi)


class FactorCombiner:
    """Combine des professeurs par le modèle à un facteur (une analyse par dimension V, A), sans absents.

    Historique : a servi à C1 (EXCLU) ; gardé comme outil générique (standardisé, tous professeurs présents).

    fit(sample, columns) : `sample` contient, pour chaque dimension d, les colonnes f"{d}_{professeur}" ;
    `columns[d]` liste les professeurs à combiner (ex. {"V": ["T0", "T5", "T2_clean"], ...}).
    Les poids (Bartlett, λ/ψ) sont ajustés une fois, puis transform(df) calcule la note combinée partout.
    Échelle de sortie : moy(ref) + σ(ref)·λ_ref·F̂ si une référence `scale_ref` est donnée (ex. T3 : partie
    « signal » d'un professeur), sinon le score factoriel brut (unités du facteur).
    """

    def __init__(self, columns: dict[str, list[str]], scale_ref: dict[str, dict] | None = None):
        self.columns = columns
        self.scale_ref = scale_ref or {}
        self.models: dict[str, OneFactor] = {}

    def fit(self, sample, seed: int = 0) -> "FactorCombiner":
        for d, cols in self.columns.items():
            self.models[d] = fit_one_factor(sample[[f"{d}_{c}" for c in cols]].to_numpy(), cols, seed)
        return self

    def transform(self, df, rename: dict[str, str] | None = None) -> dict[str, np.ndarray]:
        """Note combinée par dimension ; `rename` permet de remplacer un professeur (ex. une version hors pli → la version finale)."""
        rename = rename or {}
        out = {}
        for d, m in self.models.items():
            X = df[[f"{d}_{rename.get(c, c)}" for c in m.names]].to_numpy(np.float64)
            f = m.score(X)
            ref = self.scale_ref.get(d)
            out[d] = f if ref is None else ref["mean"] + ref["sd"] * ref["loading"] * f
        return out

    def report(self) -> dict:
        return {d: m.as_dict() for d, m in self.models.items()}


# =============================================================================================================
# Combinaison PROPRE avec professeurs absents (règles du 28/11) : T0 partout, T5 et T2_clean en anglais,
# T6 en français. Modèle en unités brutes, ancré sur T0.
# =============================================================================================================
class AnchoredFactorCombiner:
    """Modèle à un facteur par langue, ancré sur un professeur présent partout (T0), avec absents.

    Modèle (unités brutes, par dimension d et par langue g) : x_j = a_j + b_j · F + e_j, avec b_ancre = 1 et
    a_ancre = 0 : F est la « partie signal » de T0, exprimée sur l'échelle de T0 (même moyenne).
    - Anglais (ancre + 2 professeurs, ex. T5 et T2_clean) : le modèle est juste identifié ; sur les lignes où les
      trois sont présents, var(F) = c01·c02/c12, b1 = c12/c02, b2 = c12/c01 (c = covariances), ce qui est la
      solution exacte de l'analyse factorielle à un facteur (sklearn FactorAnalysis donne la même chose à 1e-4,
      vérifié dans le script 08).
    - Français (ancre + 1 professeur, T6) : 2 indicateurs ne suffisent pas. Hypothèse d'identification :
      **la variance d'erreur de T0 est la même en français et en anglais**. Raison : T0 est calculé par les
      organisateurs avec la même méthode (NRC v2.1 sur la traduction anglaise) dans les 4 chambres. Alors
      var(F_fr) = var(T0_fr) − ψ_T0, b_T6 = cov(T0, T6)/var(F_fr). Limite : la traduction ajoute peut-être du
      bruit en français (ψ_T0 sous-estimé → poids de T0 trop fort en français).
    - ψ_j = var(x_j) − b_j²·var(F), borné à PSI_MIN·var(x_j) (cas de Heywood).
    Score (Bartlett, professeurs disponibles seulement) : F̂ = μ_F + Σ_j w_j (x_j − μ_j) / Σ_j w_j b_j,
    w_j = b_j/ψ_j ; un professeur absent (NaN) sort simplement des deux sommes : poids recalculés ligne à ligne.
    Fiabilité de la combinaison (R² attendu contre F) : S/(1+S), S = var(F)·Σ b_j²/ψ_j (professeurs présents).
    Tout est ajusté une fois sur le TRAIN (règle 3) et sauvegardé en JSON ; transform() ne fait qu'appliquer.
    """

    def __init__(self, anchor: str = "T0", groups: dict[str, list[str]] | None = None):
        self.anchor = anchor
        self.groups = groups or {"en": ["T5", "T2_clean"], "fr": ["T6"]}
        self.params: dict = {}

    @staticmethod
    def _cov(x, y):
        return float(np.cov(x, y)[0, 1])

    def fit(self, df, lang: np.ndarray) -> "AnchoredFactorCombiner":
        """df : colonnes f"{d}_{professeur}" ; lang : "fr"/"en" par ligne. Langue anglaise d'abord (ψ_T0)."""
        for d in ("V", "A"):
            P = {}
            g_en = lang == "en"
            cols = [self.anchor] + self.groups["en"]
            X = df.loc[g_en, [f"{d}_{c}" for c in cols]].to_numpy(np.float64)
            X = X[np.isfinite(X).all(1)]
            C = np.cov(X, rowvar=False)
            varF = C[0, 1] * C[0, 2] / C[1, 2]
            b = np.array([1.0, C[1, 2] / C[0, 2], C[1, 2] / C[0, 1]])
            psi = np.maximum(np.diag(C) - b ** 2 * varF, PSI_MIN * np.diag(C))
            P["en"] = {"teachers": cols, "mu": X.mean(0).tolist(), "b": b.tolist(), "psi": psi.tolist(),
                       "varF": float(varF), "n": int(len(X))}
            psi0 = float(psi[0])
            g_fr = lang == "fr"
            cols = [self.anchor] + self.groups["fr"]
            X = df.loc[g_fr, [f"{d}_{c}" for c in cols]].to_numpy(np.float64)
            X = X[np.isfinite(X).all(1)]
            C = np.cov(X, rowvar=False)
            varF = max(C[0, 0] - psi0, PSI_MIN * C[0, 0])
            b = np.array([1.0, C[0, 1] / varF])
            psi = np.maximum(np.diag(C) - b ** 2 * varF, PSI_MIN * np.diag(C))
            psi[0] = C[0, 0] - varF
            P["fr"] = {"teachers": cols, "mu": X.mean(0).tolist(), "b": b.tolist(), "psi": psi.tolist(),
                       "varF": float(varF), "n": int(len(X))}
            for g in ("en", "fr"):
                p = P[g]
                b, psi, vF = np.array(p["b"]), np.array(p["psi"]), p["varF"]
                p["rho2"] = (b ** 2 * vF / (b ** 2 * vF + psi)).tolist()      # fiabilité de chaque professeur
                w = b / psi
                p["weights_norm"] = (w * b / np.sum(w * b)).tolist()           # part de chaque professeur dans F̂
                S = vF * np.sum(b ** 2 / psi)
                p["composite_rho2"] = float(S / (1 + S))
                p["mu_F"] = p["mu"][0]
            self.params[d] = P
        return self

    def transform(self, df, lang: np.ndarray) -> dict[str, np.ndarray]:
        """Note combinée par dimension (échelle de T0), professeurs absents gérés ligne à ligne."""
        out = {}
        for d, P in self.params.items():
            res = np.full(len(df), np.nan)
            for g, p in P.items():
                m = lang == g
                X = df.loc[m, [f"{d}_{c}" for c in p["teachers"]]].to_numpy(np.float64)
                b, psi, mu = np.array(p["b"]), np.array(p["psi"]), np.array(p["mu"])
                w = b / psi
                ok = np.isfinite(X)
                Z = np.where(ok, X - mu, 0.0)
                num = (Z * w).sum(1)
                den = (ok * w * b).sum(1)
                res[m] = p["mu_F"] + num / den
            out[d] = res
        return out

    def row_reliability(self, df, lang: np.ndarray) -> dict[str, np.ndarray]:
        """Fiabilité attendue S/(1+S) de chaque ligne selon les professeurs présents (diagnostic)."""
        out = {}
        for d, P in self.params.items():
            res = np.full(len(df), np.nan)
            for g, p in P.items():
                m = lang == g
                ok = np.isfinite(df.loc[m, [f"{d}_{c}" for c in p["teachers"]]].to_numpy(np.float64))
                b, psi = np.array(p["b"]), np.array(p["psi"])
                S = p["varF"] * (ok * b ** 2 / psi).sum(1)
                res[m] = S / (1 + S)
            out[d] = res
        return out

    def as_dict(self) -> dict:
        return {"anchor": self.anchor, "groups": self.groups, "params": self.params}

    @classmethod
    def from_dict(cls, obj: dict) -> "AnchoredFactorCombiner":
        c = cls(obj["anchor"], obj["groups"])
        c.params = obj["params"]
        return c


class EqualCombiner:
    """C_eq_clean : moyenne simple des professeurs **standardisés** disponibles, par langue, échelle de T0.

    z_j = (x_j − μ_j,g)/σ_j,g (moyennes et écarts-types par langue g, ajustés sur le train) ; z̄ = moyenne des z
    présents ; note = μ_T0,g + σ_T0,g · z̄ / σ(z̄)_g. Choix « sans estimation de poids » : robuste si les erreurs
    des professeurs sont corrélées (ce que l'analyse factorielle ne peut pas voir avec 2-3 professeurs).
    """

    def __init__(self, anchor: str = "T0", groups: dict[str, list[str]] | None = None):
        self.anchor = anchor
        self.groups = groups or {"en": ["T5", "T2_clean"], "fr": ["T6"]}
        self.params: dict = {}

    def _zbar(self, X, p):
        Z = (X - np.array(p["mu"])) / np.array(p["sd"])
        return np.nanmean(Z, axis=1)

    def fit(self, df, lang: np.ndarray) -> "EqualCombiner":
        for d in ("V", "A"):
            self.params[d] = {}
            for g in ("en", "fr"):
                cols = [self.anchor] + self.groups[g]
                X = df.loc[lang == g, [f"{d}_{c}" for c in cols]].to_numpy(np.float64)
                p = {"teachers": cols, "mu": np.nanmean(X, 0).tolist(), "sd": np.nanstd(X, 0).tolist()}
                zb = self._zbar(X, p)
                p["zbar_sd"] = float(np.std(zb))
                self.params[d][g] = p
        return self

    def transform(self, df, lang: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for d, P in self.params.items():
            res = np.full(len(df), np.nan)
            for g, p in P.items():
                m = lang == g
                X = df.loc[m, [f"{d}_{c}" for c in p["teachers"]]].to_numpy(np.float64)
                res[m] = p["mu"][0] + p["sd"][0] * self._zbar(X, p) / p["zbar_sd"]
            out[d] = res
        return out

    def as_dict(self) -> dict:
        return {"anchor": self.anchor, "groups": self.groups, "params": self.params}

    @classmethod
    def from_dict(cls, obj: dict) -> "EqualCombiner":
        c = cls(obj["anchor"], obj["groups"])
        c.params = obj["params"]
        return c
