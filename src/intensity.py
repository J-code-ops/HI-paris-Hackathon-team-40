"""T7 — « intensité » du discours, SANS lexique émotionnel, calculée sur le texte brut seul.

Six composantes par discours (texte d'origine, aucune colonne fournie) :
  e = nombre de « ! » / max(nombre de phrases, 1)
  q = nombre de « ? » / max(nombre de phrases, 1)
  c = part des mots de ≥ 3 lettres entièrement en majuscules, hors sigles courants (SIGLES) et hors noms
      d'orateurs (« Mr. REID », « Mrs. PELOSI » : au Congrès, 99,97 % des textes en contiennent — ce n'est pas
      de l'emphase)
  r = répétitions (« !! », « ?! » / « !? », « ... » / « … », mots identiques consécutifs) / nombre de mots
  k = intensificateurs et marqueurs de véhémence (notre liste courte, FR ou EN selon la langue) / nombre de mots
  i = mentions d'interruption ((Exclamations), (Protestations), (Applaudissements)…, « Order! », « Hear, hear »)
Normalisation : log(1 + x), puis z-score PAR CHAMBRE (moyennes et écarts-types du train, figés) ; chambre inconnue
→ normalisation poolée (toutes chambres du train). Pour i à l'Assemblée, z-score aussi par période (≤ 2007 /
2008-2022 / ≥ 2023), car le formatage des didascalies change ; date absente → normalisation de la chambre.
Une composante constante dans une chambre (écart-type nul, ex. i au Sénat) vaut 0.
Combinaison : T7 = 1re composante principale des 6 z-scores sur le train, orientée pour être positivement corrélée
à T0_A (consigne). Constat du 28/11 : les 6 z-scores sont presque indépendants (|r| ≤ 0,11), la 1re composante
(20 % de la variance) oppose « ! » et « ? » et n'est pas corrélée à T0_A (r ≈ 0,00) ; variante `mode="equal"`
(T7eq) = somme des 6 z-scores (chaque composante va dans le sens « plus intense »), r(T0_A) = 0,18 en français
sur le train. Tout est ajusté une fois (fit) et sauvegardé (work/artifacts/t7.json), puis appliqué (transform).
`punctuation_only=True` : version « ponctuation » (e, q, r, c ; normalisation poolée) pour le mode langue inconnue.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

COMPONENTS = ["e", "q", "c", "r", "k", "i"]
PUNCT = ["e", "q", "c", "r"]
SIGLES = {"UK", "US", "USA", "EU", "UE", "NHS", "SNCF", "PLF", "PLFSS", "NATO", "OTAN", "UN", "ONU", "GDP", "PIB",
          "TVA", "VAT", "CEO", "MP", "MPS", "BBC", "FBI", "CIA", "IRS", "EPA", "DOD", "VA", "COVID", "SIDA", "AIDS",
          "HIV", "VIH", "RER", "RATP", "EDF", "CSG", "RSA", "SMIC", "PME", "TPE", "CNRS", "INSEE", "OCDE", "OECD",
          "IMF", "FMI", "WTO", "OMC", "CGT", "CFDT", "RN", "LR", "LFI", "PS", "UMP", "UDI", "MODEM", "LREM", "GDR",
          "SNP", "DUP", "LGBT", "PPE", "ISF", "IFI", "CICE", "CAF", "ARS", "HLM", "TGV", "SNCB", "NASA", "NSA",
          "DHS", "HHS", "USDA", "FDA", "SEC", "GAO", "CBO", "OMB", "ICE", "TSA", "FEMA", "ACA", "II", "III", "IV",
          "VI", "VII", "VIII", "IX", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XX", "XXI", "AMENDMENT", "SEC."}
INTENSIFIERS = {
    "fr": {"très", "vraiment", "absolument", "totalement", "jamais", "scandale", "honte", "inadmissible",
           "inacceptable", "mensonge"},
    "en": {"very", "really", "absolutely", "totally", "never", "outrageous", "disgrace", "shameful",
           "unacceptable", "lie"},
}
FR = ("assemblee", "senat")
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SENT_RE = re.compile(r"[.!?…]+")
SPEAKER_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr|Madam|M|Mme)\.?\s+[A-Z][A-Z'’\-]+(?:\s+of\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)?")
REPEAT_RE = re.compile(r"!{2,}|\?!|!\?|\.{3,}|…")
INTERRUPT_RE = re.compile(r"\((?:[^()]*?)(?:Exclamations|Protestations|Applaudissements|Rires|Murmures|Huées|"
                          r"Interruptions?|Brouhaha|Mouvements?)[^()]*\)|\bOrder[!.,]|\bHear,? hear\b|\[Interruption\]",
                          re.IGNORECASE)


def raw_components(text: str, lang: str) -> list[float]:
    """Les 6 composantes brutes (avant log et z-score) d'un texte."""
    t = text or ""
    n_sent = max(len(SENT_RE.findall(t)), 1)
    words = WORD_RE.findall(t)
    n_w = max(len(words), 1)
    caps_text = SPEAKER_RE.sub(" ", t)
    caps = [w for w in WORD_RE.findall(caps_text) if len(w) >= 3 and w.isupper() and w not in SIGLES]
    low = [w.lower() for w in words]
    rep = len(REPEAT_RE.findall(t)) + sum(1 for a, b in zip(low, low[1:]) if a == b)
    lex = INTENSIFIERS.get(lang, INTENSIFIERS["fr"] | INTENSIFIERS["en"])
    return [t.count("!") / n_sent, t.count("?") / n_sent, len(caps) / n_w, rep / n_w,
            sum(1 for w in low if w in lex) / n_w, float(len(INTERRUPT_RE.findall(t)))]


def raw_batch(args) -> list[list[float]]:
    texts, langs = args
    return [raw_components(t, g) for t, g in zip(texts, langs)]


def period(source: pd.Series, date: pd.Series | None) -> np.ndarray:
    """Période de formatage, seulement à l'Assemblée : ≤ 2007 / 2008-2022 / ≥ 2023 ; sinon ''."""
    out = np.full(len(source), "", dtype=object)
    if date is None:
        return out
    y = pd.to_datetime(date, errors="coerce").dt.year.to_numpy()
    m = (source.to_numpy() == "assemblee") & np.isfinite(y)
    out[m & (y <= 2007)] = "≤2007"
    out[m & (y >= 2008) & (y <= 2022)] = "2008-2022"
    out[m & (y >= 2023)] = "≥2023"
    return out


class IntensityT7:
    """T7 : fit (train) → normalisations par chambre (+ période pour i), ACP ; transform partout."""

    def __init__(self, mode: str = "pca"):
        self.mode = mode              # "pca" (T7) ou "equal" (T7eq)
        self.norm: dict = {}          # {groupe: {composante: [mu, sd]}}
        self.w: list[float] = []
        self.score_mu = 0.0
        self.score_sd = 1.0
        self.report: dict = {}

    @staticmethod
    def raw(df: pd.DataFrame, workers: int = 1, block: int = 20_000) -> np.ndarray:
        from .teachers import language

        texts = df["clean_text"].fillna("").astype(str).tolist()
        src = df["source"] if "source" in df else pd.Series(["inconnue"] * len(df))
        langs = language(src).tolist() if "lang" not in df else df["lang"].tolist()
        jobs = [(texts[i:i + block], langs[i:i + block]) for i in range(0, len(texts), block)]
        if workers > 1 and len(jobs) > 1:
            from multiprocessing import Pool

            with Pool(workers) as p:
                rows = [r for b in p.imap(raw_batch, jobs) for r in b]
        else:
            rows = [r for j in jobs for r in raw_batch(j)]
        return np.log1p(np.asarray(rows, np.float64).reshape(-1, 6))

    def _z(self, L: np.ndarray, source: pd.Series, per: np.ndarray, cols=COMPONENTS, pooled_only=False) -> np.ndarray:
        Z = np.zeros((len(L), len(cols)))
        src = source.to_numpy() if source is not None else np.full(len(L), "inconnue")
        for j, c in enumerate(cols):
            jj = COMPONENTS.index(c)
            keys = np.full(len(L), "__pooled__", dtype=object)
            if not pooled_only:
                known = np.isin(src, [k for k in self.norm if k in ("assemblee", "senat", "uk_commons", "us_congress")])
                keys[known] = src[known]
                if c == "i":
                    pk = np.array([f"assemblee|{p}" if p else "" for p in per], dtype=object)
                    use = (pk != "") & np.isin(pk, list(self.norm))
                    keys[use] = pk[use]
            for k in np.unique(keys):
                mu, sd = self.norm[k][c]
                m = keys == k
                Z[m, j] = 0.0 if sd == 0 else (L[m, jj] - mu) / sd
        return Z

    def fit(self, df: pd.DataFrame, t0_A: np.ndarray, workers: int = 1, L: np.ndarray | None = None) -> "IntensityT7":
        L = self.raw(df, workers) if L is None else L
        src = df["source"]
        per = period(src, df.get("date"))
        groups = {"__pooled__": np.ones(len(L), bool)}
        for s in sorted(src.unique()):
            groups[s] = (src == s).to_numpy()
        for p in ("≤2007", "2008-2022", "≥2023"):
            m = per == p
            if m.sum() > 100:
                groups[f"assemblee|{p}"] = m
        self.norm = {g: {c: [float(L[m, j].mean()), float(L[m, j].std())] for j, c in enumerate(COMPONENTS)}
                     for g, m in groups.items()}
        Z = self._z(L, src, per)
        C = np.cov(Z, rowvar=False)
        evals, evecs = np.linalg.eigh(C)
        w = evecs[:, -1] if self.mode == "pca" else np.ones(len(COMPONENTS))
        s = Z @ w
        if np.corrcoef(s, t0_A)[0, 1] < 0:
            w, s = -w, -s
        self.w, self.score_mu, self.score_sd = w.tolist(), float(s.mean()), float(s.std())
        self.report = {"loadings": dict(zip(COMPONENTS, np.round(w, 4).tolist())),
                       "explained": float(evals[-1] / evals.sum()), "eigenvalues": evals[::-1].tolist()}
        return self

    def transform(self, df: pd.DataFrame, workers: int = 1, L: np.ndarray | None = None) -> np.ndarray:
        """Score T7 standardisé (moyenne 0, écart-type 1 sur le train)."""
        L = self.raw(df, workers) if L is None else L
        src = df["source"] if "source" in df else pd.Series(["inconnue"] * len(L))
        Z = self._z(L, src, period(src, df.get("date")))
        return ((Z @ np.asarray(self.w)) - self.score_mu) / self.score_sd

    def punctuation(self, df: pd.DataFrame, workers: int = 1, L: np.ndarray | None = None) -> np.ndarray:
        """Partie ponctuation (e, q, c, r), normalisation poolée, somme des z (mode langue inconnue)."""
        L = self.raw(df, workers) if L is None else L
        Z = self._z(L, None, np.full(len(L), ""), cols=PUNCT, pooled_only=True)
        return Z @ np.asarray([self.w[COMPONENTS.index(c)] for c in PUNCT])

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"mode": self.mode, "norm": self.norm, "w": self.w, "score_mu": self.score_mu,
                                          "score_sd": self.score_sd, "report": self.report}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "IntensityT7":
        o = json.loads(Path(path).read_text())
        t = cls(o.get("mode", "pca"))
        t.norm, t.w, t.score_mu, t.score_sd, t.report = o["norm"], o["w"], o["score_mu"], o["score_sd"], o["report"]
        return t
