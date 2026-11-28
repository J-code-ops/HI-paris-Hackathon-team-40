"""Professeurs sans étiquette (tous PROPRES : aucun modèle pré-entraîné) : T0, T4, T1best, T5, T6, T2_clean.

Rappel : il n'y a pas de vraie note. Un « professeur » est une note fabriquée qui devrait être corrélée à la
cible. Plusieurs professeurs seront ensuite combinés par analyse factorielle (étape ultérieure).

T0 — `nrc_V_mean` / `nrc_A_mean` tels quels. C'est la moyenne des notes NRC VAD des mots du texte (calculée par
     les organisateurs sur la traduction anglaise). Référence de base, aucun apprentissage.

T4 — 1re composante principale (ACP) d'un petit groupe de variables NRC / contextuelles **orientées** :
     les variables « négatives » (ex. part de mots très négatifs) sont multipliées par −1 pour que toutes aillent
     dans le même sens que la dimension visée. Pourquoi l'ACP : si chaque variable = signal commun + bruit
     propre, la 1re composante des variables standardisées est la combinaison linéaire qui capte le plus de
     signal commun ; elle débruite la moyenne seule (qui ne regarde que le centre de la distribution des mots)
     en ajoutant médiane, quantiles et fractions extrêmes.
     Remise à l'échelle : la composante (sans unité) est ramenée à la moyenne et à l'écart-type de T0 sur le
     train, pour être lisible comme une note dans [0,1] et directement soumissible.

T1best — NRC VAD v2.1 par phrases, négation, sans parenthèses (src/lexicon.py), texte original FR ou EN.
T5 — normes de Warriner et al. (2013), même découpage, textes anglais seulement (absent = NaN en français).
T6 — normes françaises natives FAN (2014) + Bonin (2018), même découpage, textes français seulement.
T2_clean — TF-IDF (mots + caractères) + Ridge entraîné **de zéro** sur EmoBank (10 062 phrases notées par des
     humains, V et A ramenés à [0,1] par (v−1)/4), appliqué phrase par phrase aux textes anglais.

Règle du projet : l'ACP est ajustée **une seule fois** (sur le train), sauvegardée dans work/artifacts/, puis
seulement appliquée (au test, et plus tard au contrôle live). Calculs de covariance en float64.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Variables orientées de T4 : (+1) = va dans le sens de la dimension, (−1) = sens inverse.
T4_SPEC: dict[str, dict[str, int]] = {
    "V": {
        "nrc_V_mean": +1, "nrc_V_median": +1, "nrc_V_q10": +1, "nrc_V_q90": +1, "nrc_V_fraction_above_060": +1,
        "ctx_extreme_positive_fraction": +1, "ctx_positive_high_arousal_fraction": +1,
        "nrc_V_fraction_below_040": -1, "ctx_extreme_negative_fraction": -1, "ctx_negative_high_arousal_fraction": -1,
    },
    "A": {
        "nrc_A_mean": +1, "nrc_A_median": +1, "nrc_A_q10": +1, "nrc_A_q90": +1, "nrc_A_fraction_above_060": +1,
        # NB : ctx_high_arousal_fraction est strictement identique à nrc_A_fraction_above_060 dans les données
        # (vérifié à l'étape 2) ; on la garde pour respecter la spécification, ce qui double son poids.
        "ctx_high_arousal_fraction": +1,
        "nrc_A_fraction_below_040": -1,
    },
}
# Colonne NRC de référence pour l'orientation du signe et la remise à l'échelle.
T0_COL = {"V": "nrc_V_mean", "A": "nrc_A_mean"}


def t0(df: pd.DataFrame) -> pd.DataFrame:
    """Professeur T0 : notes NRC brutes (float32), colonnes V et A."""
    return pd.DataFrame({"id": df["id"].values,
                         "V": df[T0_COL["V"]].astype(np.float32).values,
                         "A": df[T0_COL["A"]].astype(np.float32).values})


@dataclass
class OrientedPCA1:
    """1re composante principale de variables orientées et standardisées, remise à l'échelle de T0.

    Attributs appris (tous sauvegardés en JSON, lisibles à l'œil) :
      mu, sd        : moyenne et écart-type de chaque variable orientée (standardisation) ;
      w             : vecteur propre principal (poids de la combinaison) ;
      score_mu/sd   : moyenne et écart-type de la composante sur le jeu d'ajustement ;
      target_mu/sd  : moyenne et écart-type de T0 sur le jeu d'ajustement (échelle de sortie) ;
      explained     : part de variance expliquée par la 1re composante (diagnostic).
    """

    dim: str
    columns: list[str]
    signs: list[int]
    mu: list[float] = field(default_factory=list)
    sd: list[float] = field(default_factory=list)
    w: list[float] = field(default_factory=list)
    score_mu: float = 0.0
    score_sd: float = 1.0
    target_mu: float = 0.0
    target_sd: float = 1.0
    explained: float = 0.0
    eigenvalues: list[float] = field(default_factory=list)

    @classmethod
    def from_spec(cls, dim: str, spec: dict[str, int] | None = None) -> "OrientedPCA1":
        spec = spec or T4_SPEC[dim]
        return cls(dim=dim, columns=list(spec), signs=list(spec.values()))

    def _oriented(self, df: pd.DataFrame) -> np.ndarray:
        # float64 ici : la standardisation et la covariance doivent être précises (règle du projet).
        return df[self.columns].to_numpy(np.float64) * np.asarray(self.signs, np.float64)

    def fit(self, df: pd.DataFrame) -> "OrientedPCA1":
        x = self._oriented(df)
        mu, sd = x.mean(0), x.std(0)
        z = (x - mu) / sd
        cov = np.cov(z, rowvar=False)               # = matrice de corrélation des variables orientées
        evals, evecs = np.linalg.eigh(cov)          # valeurs propres croissantes
        w = evecs[:, -1]
        # Le signe d'un vecteur propre est arbitraire : on l'oriente pour que la composante soit positivement
        # corrélée à la moyenne NRC (même sens que la dimension visée).
        ref = (df[T0_COL[self.dim]].to_numpy(np.float64))
        s = z @ w
        if np.corrcoef(s, ref)[0, 1] < 0:
            w, s = -w, -s
        self.mu, self.sd, self.w = mu.tolist(), sd.tolist(), w.tolist()
        self.score_mu, self.score_sd = float(s.mean()), float(s.std())
        self.target_mu, self.target_sd = float(ref.mean()), float(ref.std())
        self.eigenvalues = evals[::-1].tolist()
        self.explained = float(evals[-1] / evals.sum())
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Applique l'ACP ajustée (sans rien réajuster) et renvoie la note en float32."""
        z = (self._oriented(df) - np.asarray(self.mu)) / np.asarray(self.sd)
        s = (z @ np.asarray(self.w) - self.score_mu) / self.score_sd
        return (self.target_mu + self.target_sd * s).astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> "OrientedPCA1":
        return cls(**json.loads(path.read_text()))


# =============================================================================================================
# Classes de professeurs : interface commune score(df) → DataFrame (id, V, A), échelle [0,1] native.
# Les scripts 02, 04a-04d1 et le notebook de rendu utilisent ces classes (une seule source de code).
# =============================================================================================================
class Teacher:
    """Professeur : fabrique une note (V, A) sans vraie étiquette.

    Attributs : `name` (nom du candidat correspondant dans work/candidates/) et `family` (1 colonnes fournies,
    2 lexique, 3 données externes annotées). `score(df)` calcule la note ; `cached(split)` relit la note déjà calculée.
    """

    name = "?"
    family = 0

    def score(self, df: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def cached(self, split: str) -> pd.DataFrame:
        from .candidates import load_candidate

        return load_candidate(self.name, split)


class T0Teacher(Teacher):
    """T0 : colonnes nrc_V_mean / nrc_A_mean fournies (moyenne NRC VAD v2.1 sur la traduction anglaise)."""

    name, family = "T0", 1

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        return t0(df)


class T4Teacher(Teacher):
    """T4 : 1re composante principale des variables B/H orientées (classe OrientedPCA1), échelle de T0.

    fit(train) ajuste et sauvegarde les deux ACP (work/artifacts/t4_pca_{V,A}.json) ; sinon elles sont relues.
    """

    name, family = "T4", 1

    def __init__(self, artifacts: Path | None = None):
        from .config import ARTIFACTS

        self.dir = artifacts or ARTIFACTS
        self.pcas = {}

    def fit(self, train_df: pd.DataFrame) -> "T4Teacher":
        for d in ("V", "A"):
            self.pcas[d] = OrientedPCA1.from_spec(d).fit(train_df)
            self.pcas[d].save(self.dir / f"t4_pca_{d}.json")
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        for d in ("V", "A"):
            if d not in self.pcas:
                self.pcas[d] = OrientedPCA1.load(self.dir / f"t4_pca_{d}.json")
        return pd.DataFrame({"id": df["id"].values, "V": self.pcas["V"].transform(df),
                             "A": self.pcas["A"].transform(df)})


class T1Teacher(Teacher):
    """T1 : lexique NRC VAD par morceaux sur le texte original (src/lexicon.py), 8 variantes calculées.

    score(df) renvoie la variante choisie par dimension (décision du 28/11 : phrases, négation, sans parenthèses,
    pour V comme pour A — choix fixé a priori, pas sélectionné sur des professeurs pré-entraînés) ;
    score_all(df) renvoie toutes les variantes. Parallélisé par multiprocessing (fork sous Linux).
    """

    name, family = "T1best", 2

    def __init__(self, variant_V: str = "sent_neg1_par0", variant_A: str = "sent_neg1_par0", workers: int = 12):
        self.variant_V, self.variant_A, self.workers = variant_V, variant_A, workers

    def score_all(self, df: pd.DataFrame, block: int = 5_000) -> pd.DataFrame:
        from multiprocessing import Pool

        from .lexicon import score_batch

        texts, sources = df["clean_text"].tolist(), df["source"].tolist()
        jobs = [(texts[i:i + block], sources[i:i + block]) for i in range(0, len(texts), block)]
        if self.workers > 1 and len(jobs) > 1:
            with Pool(self.workers) as pool:
                rows = [r for b in pool.imap(score_batch, jobs, chunksize=1) for r in b]
        else:
            rows = [r for j in jobs for r in score_batch(j)]
        out = pd.DataFrame(rows).astype(np.float32)
        out.insert(0, "id", df["id"].values)
        return out

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        a = self.score_all(df)
        return pd.DataFrame({"id": a["id"], "V": a[f"V_{self.variant_V}"], "A": a[f"A_{self.variant_A}"]})


LANG_FR_SOURCES = ("assemblee", "senat")
EN_SOURCES = ("uk_commons", "us_congress")


def language(source: pd.Series | np.ndarray) -> np.ndarray:
    """Langue d'un texte d'après sa chambre : "fr" pour assemblee/senat, "en" sinon (source inconnue → "en")."""
    return np.where(pd.Series(source).isin(LANG_FR_SOURCES).to_numpy(), "fr", "en")


class LexiconTeacher(Teacher):
    """Professeur « lexique humain par morceaux » pour une seule langue (T5 : Warriner/anglais ; T6 : FR).

    Variante unique sent_neg1_par0 (comme T1best). Texte de l'autre langue, ou sans aucun mot reconnu → NaN
    (professeur absent). score() renvoie aussi `coverage` (part des mots reconnus) et `n_found`.
    """

    def __init__(self, name: str, lexicon: str, lang: str, workers: int = 12):
        self.name, self.family, self.lexicon, self.lang, self.workers = name, 2, lexicon, lang, workers

    def score(self, df: pd.DataFrame, block: int = 5_000) -> pd.DataFrame:
        from multiprocessing import Pool

        from .lexicon import score_batch_lex

        lang = language(df["source"])
        keep = np.flatnonzero(lang == self.lang)
        texts = df["clean_text"].to_numpy()[keep].tolist()
        jobs = [(texts[i:i + block], [self.lang] * len(texts[i:i + block]), self.lexicon)
                for i in range(0, len(texts), block)]
        if self.workers > 1 and len(jobs) > 1:
            with Pool(self.workers) as pool:
                rows = [r for b in pool.imap(score_batch_lex, jobs, chunksize=1) for r in b]
        else:
            rows = [r for j in jobs for r in score_batch_lex(j)]
        out = np.full((len(df), 4), np.nan)
        if rows:
            out[keep] = np.asarray(rows, np.float64)
        return pd.DataFrame({"id": df["id"].values, "V": out[:, 0].astype(np.float32),
                             "A": out[:, 1].astype(np.float32), "coverage": out[:, 2].astype(np.float32),
                             "n_found": out[:, 3].astype(np.float32)})


class T5Teacher(LexiconTeacher):
    """T5 : normes de Warriner et al. (2013), 13 915 lemmes anglais, textes anglais seulement."""

    def __init__(self, workers: int = 12):
        super().__init__("T5", "warriner", "en", workers)


class T6Teacher(LexiconTeacher):
    """T6 : normes françaises natives FAN (Monnier & Syssau 2014) + Bonin et al. (2018), textes français."""

    def __init__(self, workers: int = 12):
        super().__init__("T6", "fr_norms", "fr", workers)


class T2CleanTeacher(Teacher):
    """T2_clean : TF-IDF + Ridge entraîné de zéro sur EmoBank, appliqué phrase par phrase aux textes anglais.

    Pourquoi : EmoBank est le seul corpus disponible de **phrases** notées en V et A par des humains ; un modèle
    appris dessus capte des indices que la moyenne de mots ne voit pas (tournures, négations longues, ironie
    légère…), avec des erreurs a priori différentes de celles des lexiques (indépendance des professeurs).
    fit() : alpha choisi sur la partie dev d'EmoBank, modèle réajusté sur train + dev, R² rapporté sur la partie
    test (jamais vue). Perspective « lecteur + écrivain » moyennée : c'est la note fournie dans emobank.csv.
    score() : chaque phrase (parenthèses retirées) est notée, puis moyenne pondérée par le nombre de mots ;
    textes français → NaN (EmoBank est anglais). Artefact : work/artifacts/t2_clean.joblib.
    """

    name, family = "T2_clean", 3
    ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0)

    def __init__(self, path: Path | None = None):
        from .config import ARTIFACTS

        self.path = path or ARTIFACTS / "t2_clean.joblib"
        self.vec = self.models = None
        self.report: dict = {}

    @staticmethod
    def _vectorizer():
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion

        return FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     lowercase=True, dtype=np.float32)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                     max_features=200_000, lowercase=True, dtype=np.float32)),
        ])

    def fit(self, emobank_csv: Path, log=print) -> dict:
        import joblib
        from sklearn.linear_model import Ridge

        from .metrics import r2_sse

        eb = pd.read_csv(emobank_csv).dropna(subset=["text"])
        y = ((eb[["V", "A"]].to_numpy(np.float64) - 1) / 4)
        sp = eb["split"].to_numpy()
        tr, dv, te = sp == "train", sp == "dev", sp == "test"
        vec = self._vectorizer().fit(eb.loc[tr, "text"])
        Xtr, Xdv = vec.transform(eb.loc[tr, "text"]), vec.transform(eb.loc[dv, "text"])
        best = {}
        for j, d in enumerate("VA"):
            scores = {a: r2_sse(y[dv, j], Ridge(alpha=a).fit(Xtr, y[tr, j]).predict(Xdv)) for a in self.ALPHAS}
            best[d] = max(scores, key=scores.get)
            log(f"[T2_clean] {d} : R² dev par alpha {({k: round(v, 3) for k, v in scores.items()})} → {best[d]}")
        trdv = tr | dv
        self.vec = self._vectorizer().fit(eb.loc[trdv, "text"])
        X, Xte = self.vec.transform(eb.loc[trdv, "text"]), self.vec.transform(eb.loc[te, "text"])
        self.models = {d: Ridge(alpha=best[d]).fit(X, y[trdv, j]) for j, d in enumerate("VA")}
        self.report = {"n_train_dev": int(trdv.sum()), "n_test": int(te.sum()), "alpha": best}
        for j, d in enumerate("VA"):
            p = self.models[d].predict(Xte)
            self.report[f"test_r2_{d}"] = r2_sse(y[te, j], p)
            self.report[f"test_r_{d}"] = float(np.corrcoef(y[te, j], p)[0, 1])
        joblib.dump({"vec": self.vec, "models": self.models, "report": self.report}, self.path)
        log(f"[T2_clean] test EmoBank : {self.report}")
        return self.report

    def load(self) -> "T2CleanTeacher":
        import joblib

        obj = joblib.load(self.path)
        self.vec, self.models, self.report = obj["vec"], obj["models"], obj["report"]
        return self

    def score(self, df: pd.DataFrame, batch: int = 200_000) -> pd.DataFrame:
        from .chunking import aggregate, explode_sentences

        if self.vec is None:
            self.load()
        en = np.flatnonzero(language(df["source"]) == "en")
        sents, idx, w = explode_sentences(df["clean_text"].to_numpy()[en].tolist())
        p = np.empty((len(sents), 2))
        for i in range(0, len(sents), batch):
            X = self.vec.transform(sents[i:i + batch])
            p[i:i + batch, 0] = self.models["V"].predict(X)
            p[i:i + batch, 1] = self.models["A"].predict(X)
        agg = aggregate(p, idx, w, len(en))
        out = np.full((len(df), 2), np.nan)
        out[en] = agg
        return pd.DataFrame({"id": df["id"].values, "V": out[:, 0].astype(np.float32),
                             "A": out[:, 1].astype(np.float32)})
