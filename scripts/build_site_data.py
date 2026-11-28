# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: LGPL-3.0
"""Données du site « Parliament Pulse » (piste 3 : émotionnalité robuste et explicable).

Transforme N'IMPORTE QUEL fichier de prédictions (format y_test_zero) en un JSON agrégé lu par le site.
Quand le modèle change, on relance ce script : tous les graphiques se mettent à jour (aucun chiffre en dur).

Principe d'explication (SHAP) :
- le modèle final est un mélange (professeurs, élève, calage) : on l'explique par un **substitut** LightGBM
  qui imite ses prédictions à partir de variables **interprétables** (``src/site_features.py``) ;
- règle 3 du projet : le substitut est **ajusté sur le TRAIN seulement** (prédictions du modèle sur un
  échantillon du train), sa fidélité est mesurée sur un holdout groupé par texte, puis il est seulement
  **appliqué** au test ;
- valeurs SHAP exactes de l'arbre via ``pred_contrib`` de LightGBM (TreeSHAP), additives : on peut les sommer
  par famille de variables.

Prérequis : ``scripts/01_convert_parquet.py`` (work/train.parquet, work/test.parquet).

Usage :
    python scripts/build_site_data.py --pred-test PRED_TEST.csv --pred-train PRED_TRAIN.csv \\
        --model-name "nom du modèle" [--out site/data/site_data.json]
    python scripts/build_site.py          # insère le JSON dans site/template.html → site/data/index.html

``--pred-train`` : prédictions du MÊME modèle sur un échantillon du train (format y_test_zero, id du train),
par exemple 200 000 lignes ; ``--pred-test`` : le fichier soumis (372 812 lignes).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du dépôt, pour importer src/
from src.config import PQ_TEST, PQ_TRAIN, SEED, SOURCES  # noqa: E402
from src.site_features import NameGuard, load_split  # noqa: E402

# nom court (utilisé dans le JSON du site) → colonne du fichier de prédictions
TARGETS = {"valence": "valence_chunks_weighted_mean", "arousal": "arousal_chunks_weighted_mean"}

# --------------------------------------------------------------------------- familles de variables

# Familles lisibles pour le public (le site affiche ces libellés).
FAMILY_RULES = [
    ("nrc_", "Vocabulary: emotion lexicon (NRC)"),
    ("ctx_", "Vocabulary in context (negation, intensity)"),
    ("glove_", "Word meaning (GloVe)"),
    ("native_", "Rhetoric (original language)"),
    ("en_", "Rhetoric (English translation)"),
    ("stage_", "Chamber reactions (stage directions)"),
    ("theme_", "Topic"),
]
PUNCT_FORMAT = {"question_density", "exclamation_density", "ellipsis_density", "period_density", "comma_density",
                "semicolon_density", "colon_density", "dash_density", "quotation_density", "parenthesis_density",
                "repeated_punctuation_density", "question_present", "exclamation_present",
                "interruption_cue_present", "uppercase_word_fraction", "n_exclam", "n_question", "caps_words",
                "starts_continuation", "ends_suspension"}
LENGTH_SHAPE = {"log_n_words", "log_n_sentences", "mean_word_length", "std_word_length", "median_word_length",
                "max_word_length", "mean_words_per_sentence", "std_words_per_sentence", "type_token_ratio",
                "hapax_type_fraction", "numeric_token_fraction", "n_words", "is_very_short"}
PROCEDURE = {"is_procedural", "negation_word_fraction"}
TIME = {"year", "days_since_election", "days_to_election", "legislature_idx"}
# Variables exclues : identifiants, contexte de séance (agrégats test+train), dates brutes, doublons.
EXCLUDE_PREFIX = ("sit_", "dev_sit_", "lex_")
EXCLUDE = {"id", "cv_group", "text_freq_log", "month", "dow", "days_since_1988", "congress_no",
           "theme_n_distinct", "theme_density"}
# Familles « forme / transcription » : servent au test de sensibilité « fond vs forme ».
FORMAT_FAMILIES = {"Punctuation & transcription format", "Chamber reactions (stage directions)"}


def feature_family(col: str) -> str:
    """Famille lisible d'une variable (pour l'agrégation additive des SHAP)."""
    for prefix, fam in FAMILY_RULES:
        if col.startswith(prefix):
            return fam
    if col in PUNCT_FORMAT:
        return "Punctuation & transcription format"
    if col in LENGTH_SHAPE:
        return "Length & word shape"
    if col in PROCEDURE:
        return "Procedure & negation"
    if col in TIME:
        return "Time & electoral cycle"
    if col == "source_code":
        return "Parliament"
    return "Other text statistics"


def interpretable_columns(df: pd.DataFrame) -> list[str]:
    """Variables numériques interprétables utilisées par le substitut."""
    # jamais les prédictions elles-mêmes (fuite) ni source_code (ajouté une seule fois à la fin)
    leak = set(TARGETS) | set(TARGETS.values()) | {"source_code"}
    cols = [c for c in df.select_dtypes("number").columns
            if c not in EXCLUDE and c not in leak and not c.startswith(EXCLUDE_PREFIX)]
    return cols + ["source_code"]


# --------------------------------------------------------------------------- chargement

def load_predictions(path: Path) -> pd.DataFrame:
    """Lit un fichier de prédictions au format y_test_zero (id, valence…, arousal…) et vérifie [0, 1]."""
    p = pd.read_csv(path)
    missing = {"id", *TARGETS.values()} - set(p.columns)
    if missing:
        raise ValueError(f"{path}: colonnes manquantes {missing}")
    vals = p[list(TARGETS.values())].to_numpy()
    if np.isnan(vals).any() or vals.min() < 0 or vals.max() > 1:
        raise ValueError(f"{path}: valeurs manquantes ou hors de [0, 1]")
    return p.rename(columns={v: k for k, v in TARGETS.items()})


def load_features(split: str, ids: np.ndarray | None = None) -> pd.DataFrame:
    """Charge le parquet converti du split, garde les lignes demandées et ajoute les variables du site."""
    df = load_split(PQ_TRAIN if split == "train" else PQ_TEST, ids)
    df["source_code"] = df["source"].map({s: i for i, s in enumerate(SOURCES)}).astype("float32")
    return df


# --------------------------------------------------------------------------- A1 : substitut (train seulement)

LGB_PARAMS = {"objective": "regression", "learning_rate": 0.06, "num_leaves": 63, "min_data_in_leaf": 80,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "verbose": -1, "num_threads": 8}


def group_holdout(df: pd.DataFrame, frac: float = 0.1, seed: int = SEED) -> np.ndarray:
    """Masque holdout : textes identiques toujours du même côté (groupes ``cv_group``)."""
    groups = df["cv_group"].to_numpy()
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    held = set(rng.choice(uniq, int(len(uniq) * frac), replace=False))
    return np.fromiter((g in held for g in groups), bool, len(groups))


def fit_surrogate(X: pd.DataFrame, y: np.ndarray, seed: int = SEED, rounds: int = 500):
    """Ajuste un substitut LightGBM (sur le train uniquement)."""
    params = {**LGB_PARAMS, "seed": seed}
    return lgb.train(params, lgb.Dataset(X, y, free_raw_data=False), rounds)


def r2(y: np.ndarray, p: np.ndarray) -> float:
    """R² classique (1 − SSE/SST)."""
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


# --------------------------------------------------------------------------- A2–A6 : SHAP

def shap_values(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """TreeSHAP exact via LightGBM : (SHAP n×p, valeur de base)."""
    contrib = model.predict(X, pred_contrib=True)
    return contrib[:, :-1], float(contrib[0, -1])


def family_matrix(sv: np.ndarray, cols: list[str]) -> pd.DataFrame:
    """Somme des SHAP par famille (valide car les SHAP sont additifs)."""
    fam = np.array([feature_family(c) for c in cols])
    return pd.DataFrame({f: sv[:, fam == f].sum(axis=1) for f in sorted(set(fam))})


def stratified_sample(df: pd.DataFrame, n: int, by: list[str], seed: int = SEED) -> pd.DataFrame:
    """Échantillon équilibré par cellules (source × année) pour les agrégats SHAP."""
    k = max(1, n // max(1, df.groupby(by).ngroups))
    # mélange aléatoire, puis au plus k lignes par cellule (groupby().apply perd les colonnes en pandas ≥ 3)
    shuffled = df.sample(frac=1.0, random_state=seed)
    return shuffled.groupby(by).head(k)


def dependence_curve(x: np.ndarray, s: np.ndarray, bins: int = 20) -> dict:
    """Courbe de dépendance : SHAP moyen par quantile de la variable, avec IC à 95 %."""
    q = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:
        return {}
    idx = np.clip(np.searchsorted(q, x, side="right") - 1, 0, len(q) - 2)
    out = {"x": [], "y": [], "lo": [], "hi": [], "n": []}
    for b in range(len(q) - 1):
        m = idx == b
        if m.sum() < 30:
            continue
        mu, se = s[m].mean(), s[m].std() / np.sqrt(m.sum())
        out["x"].append(float(np.median(x[m]))); out["y"].append(float(mu))
        out["lo"].append(float(mu - 1.96 * se)); out["hi"].append(float(mu + 1.96 * se)); out["n"].append(int(m.sum()))
    return out


# --------------------------------------------------------------------------- confidentialité des exemples

NAME_RE = re.compile(r"\b(M\.|Mme|Mlle|Mr\.?|Mrs\.?|Ms\.?|Madam|Senator|Sénateur|Ministre|Minister|Président|"
                     r"President|Speaker)\s+[A-ZÉÈÀÂ][\w'\-]+|\b[A-Z]{2,}[A-Z'\-]*\.")


def is_publishable(text: str, guard: NameGuard, max_words: int = 40) -> bool:
    """Exemple publiable (règlement, art. 7bis) : court, sans nom de personne (titre + nom, ou mot repéré par
    ``NameGuard``), sans chiffres de vote."""
    if not isinstance(text, str) or not 4 <= len(text.split()) <= max_words:
        return False
    return not NAME_RE.search(text) and not re.search(r"\d{3,}", text) and not guard.has_name(text)


# --------------------------------------------------------------------------- assemblage

ANNOTATIONS = [
    {"year": 2017, "label": "Assemblée transcript format change (Sep)", "source": "assemblee"},
    {"year": 2021, "label": "Assemblée format reverts (May)", "source": "assemblee"},
    {"year": 2022, "label": "ChatGPT released (Nov)", "source": None},
    {"year": 2007, "label": "French legislative election", "source": "assemblee"},
    {"year": 2012, "label": "French legislative election", "source": "assemblee"},
    {"year": 2017, "label": "French legislative election", "source": "assemblee"},
    {"year": 2022, "label": "French legislative election", "source": "assemblee"},
    {"year": 2024, "label": "Snap legislative election", "source": "assemblee"},
    {"year": 2016, "label": "Brexit referendum", "source": "uk_commons"},
    {"year": 2020, "label": "COVID-19 pandemic", "source": None},
]


def mean_ci(x: np.ndarray) -> tuple[float, float, float]:
    """Moyenne et IC à 95 % (normal)."""
    mu = float(x.mean()); se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return mu, mu - 1.96 * se, mu + 1.96 * se


def rnd(o, d: int = 4):
    """Arrondi récursif pour un JSON compact."""
    if isinstance(o, float):
        return round(o, d)
    if isinstance(o, dict):
        return {k: rnd(v, d) for k, v in o.items()}
    if isinstance(o, list):
        return [rnd(v, d) for v in o]
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-test", type=Path, required=True)
    ap.add_argument("--pred-train", type=Path, required=True, help="prédictions du MÊME modèle sur un échantillon du train")
    ap.add_argument("--model-name", default="unnamed model")
    ap.add_argument("--out", type=Path, default=Path("site/data/site_data.json"))
    ap.add_argument("--shap-rows", type=int, default=60_000)
    ap.add_argument("--compare", type=Path, nargs="*", default=[], help="autres fichiers de prédictions (accord entre modèles)")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731

    # --- données
    ptr, pte = load_predictions(args.pred_train), load_predictions(args.pred_test)
    tr = load_features("train", ptr["id"].to_numpy()).merge(ptr, on="id")
    te = load_features("test").merge(pte, on="id", how="inner")
    if len(te) != len(pte):
        raise ValueError("les ids du test ne correspondent pas aux variables")
    cols = interpretable_columns(tr)
    guard = NameGuard(tr["clean_text"])  # noms de personnes repérés sur le TRAIN : jamais affichés
    log(f"train {len(tr):,} lignes, test {len(te):,} lignes, {len(cols)} variables interprétables")

    data: dict = {"meta": {}, "annotations": ANNOTATIONS}
    fam_names = sorted({feature_family(c) for c in cols})

    # --- A1 : substituts (train), fidélité sur holdout groupé
    hold = group_holdout(tr)
    models, fidelity = {}, {}
    for dim in TARGETS:
        m = fit_surrogate(tr.loc[~hold, cols], tr.loc[~hold, dim].to_numpy())
        p = m.predict(tr.loc[hold, cols])
        y = tr.loc[hold, dim].to_numpy()
        src = tr.loc[hold, "source"].to_numpy()
        fidelity[dim] = {"overall": r2(y, p), **{s: r2(y[src == s], p[src == s]) for s in SOURCES}}
        models[dim] = fit_surrogate(tr[cols], tr[dim].to_numpy())  # refit complet sur le train
        log(f"substitut {dim}: fidélité R² holdout = {fidelity[dim]['overall']:.3f}")

    # --- A6 (pulse) : moyennes annuelles du MODÈLE sur tout le test
    pulse = []
    for (s, yr), g in te.groupby(["source", "year"]):
        if len(g) < 200:
            continue
        v, a = mean_ci(g["valence"].to_numpy()), mean_ci(g["arousal"].to_numpy())
        pulse.append({"source": s, "year": int(yr), "valence": v[0], "arousal": a[0], "n": int(len(g)),
                      "v_ci": [v[1], v[2]], "a_ci": [a[1], a[2]]})
    data["pulse"] = pulse

    # --- échantillon SHAP stratifié (source × année)
    sh = stratified_sample(te, args.shap_rows, ["source", "year"]).reset_index(drop=True)
    data["families"], data["beeswarm"], data["dependence"], data["interactions"] = {}, {}, {}, []
    fam_by_dim, sv_by_dim, base_by_dim = {}, {}, {}
    for dim in TARGETS:
        sv, base = shap_values(models[dim], sh[cols])
        sv_by_dim[dim], base_by_dim[dim] = sv, base
        F = family_matrix(sv, cols)
        fam_by_dim[dim] = F
        imp = F.abs().mean()
        by_src = {s: F[sh["source"].to_numpy() == s].abs().mean() for s in SOURCES}
        data["families"][dim] = sorted(
            [{"family": f, "importance": float(imp[f]), "by_source": {s: float(by_src[s][f]) for s in SOURCES}}
             for f in F.columns], key=lambda r: -r["importance"])
        # A2/A3 : top variables + nuage (beeswarm)
        feat_imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
        top = [c for c in feat_imp.index if c != "source_code"][:12]
        rng = np.random.default_rng(SEED)
        pts = rng.choice(len(sh), min(400, len(sh)), replace=False)
        data["beeswarm"][dim] = []
        for c in top:
            j = cols.index(c)
            x = sh[c].to_numpy(np.float64)
            pct = pd.Series(x).rank(pct=True).to_numpy()
            data["beeswarm"][dim].append({"feature": c, "family": feature_family(c), "importance": float(feat_imp[c]),
                                          "points": [[float(sv[i, j]), float(pct[i])] for i in pts]})
        # A4 : courbes de dépendance des 8 premières variables
        data["dependence"][dim] = [{"feature": c, **dependence_curve(sh[c].to_numpy(np.float64), sv[:, cols.index(c)])}
                                   for c in top[:8]]
        # A5 : même variable, effet par parlement (interaction source × variable)
        for c in top[:4]:
            j = cols.index(c)
            data["interactions"].append({"target": dim, "feature": c, "by_source": {
                s: dependence_curve(sh.loc[sh.source == s, c].to_numpy(np.float64), sv[sh.source.to_numpy() == s, j], 12)
                for s in SOURCES}})
    log("SHAP global, nuages, dépendances et interactions calculés")

    # --- A6 : décomposition de l'évolution (périodes de 4 ans) : Δ prédiction ≈ Σ Δ SHAP par famille
    sh["period"] = (sh["year"] // 4 * 4).astype(int)
    evolution = []
    for dim in TARGETS:
        F = fam_by_dim[dim].assign(source=sh["source"].to_numpy(), period=sh["period"].to_numpy(),
                                   pred=models[dim].predict(sh[cols]), model=sh[dim].to_numpy())
        for s, g in F.groupby("source"):
            per = g.groupby("period").mean(numeric_only=True)
            per = per[g.groupby("period").size() >= 300]
            for a, b in zip(per.index[:-1], per.index[1:]):
                d = per.loc[b] - per.loc[a]
                evolution.append({"source": s, "target": dim, "period": f"{a}-{a + 3} → {b}-{b + 3}",
                                  "total_change": float(d["pred"]), "model_change": float(d["model"]),
                                  "contributions": {f: float(d[f]) for f in fam_names if f in d}})
    data["evolution"] = evolution

    # --- A7 : thèmes × année (sur tout le test)
    theme_cols = [c for c in te.columns if c.startswith("theme_") and c not in EXCLUDE and c != "theme_dominant"]
    te["theme_dom"] = te["theme_dominant"].astype(str)
    themes = []
    # texte affiché : didascalies gardées (France), mais sans le préfixe « Mr. NOM. » des discours américains
    for df_ in (te, sh):
        df_["text_show"] = df_["text_norm"].where(df_["source"] != "us_congress", df_["text_speech"])
    pub = te[te["text_show"].map(lambda t: is_publishable(t, guard))]
    for (s, th, yr), g in te[te.theme_dom != "none"].groupby(["source", "theme_dom", "year"]):
        n_sy = int(((te.source == s) & (te.year == yr)).sum())
        if len(g) < 30:
            continue
        themes.append({"source": s, "theme": th, "year": int(yr), "share": len(g) / max(n_sy, 1),
                       "valence": float(g["valence"].mean()), "arousal": float(g["arousal"].mean()), "n": int(len(g))})
    theme_examples = {}
    for (s, th), g in pub[pub.theme_dom != "none"].groupby(["source", "theme_dom"]):
        g = g.sort_values("valence")
        theme_examples[f"{s}|{th}"] = [{"text": t, "valence": float(v), "arousal": float(a)}
                                      for t, v, a in zip(pd.concat([g.head(1), g.tail(1)])["text_show"],
                                                         pd.concat([g.head(1), g.tail(1)])["valence"],
                                                         pd.concat([g.head(1), g.tail(1)])["arousal"])]
    data["themes"], data["theme_examples"] = themes, theme_examples
    log(f"thèmes : {len(themes)} cellules")

    # --- A9 : explications locales (exemples anonymisés : extrêmes par parlement)
    examples = []
    pool = sh[sh["text_show"].map(lambda t: is_publishable(t, guard))]
    for s in SOURCES:
        g = pool[pool.source == s].drop_duplicates("text_show")
        picks = pd.concat([g.nsmallest(2, "valence"), g.nlargest(2, "valence"), g.nlargest(2, "arousal")]).drop_duplicates("text_show")
        for _, row in picks.iterrows():
            i = int(row.name)
            wf = {}
            for dim in TARGETS:
                contrib = pd.Series(sv_by_dim[dim][i], index=cols).drop("source_code")
                top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:8])
                wf[dim] = {"base": base_by_dim[dim], "items": [{"feature": k, "family": feature_family(k), "shap": float(v)}
                                                              for k, v in top.items()]}
            examples.append({"id": f"{s}-{len(examples)}", "source": s, "year": int(row["year"]), "text": row["text_show"],
                             "valence": float(row["valence"]), "arousal": float(row["arousal"]),
                             "waterfall": wf, "tokens": []})  # tokens : contributions de l'élève quand il est fourni
    data["examples"] = examples

    # --- B : explications au niveau des mots (substitut textuel ajusté sur le TRAIN)
    from src.xai_text import (TextSurrogate, checklist, exact_by_word, exact_terms, explanation_benchmark,
                              global_coefficients, lime_text, occlusion, word_shift)

    texts_tr = tr["clean_text"].fillna("")
    ts_hold = TextSurrogate().fit(texts_tr[~hold], {d: tr.loc[~hold, d].to_numpy() for d in TARGETS},
                                  sources=tr.loc[~hold, "source"])
    ph = ts_hold.predict(texts_tr[hold], sources=tr.loc[hold, "source"])
    text_fidelity = {d: r2(tr.loc[hold, d].to_numpy(), ph[d]) for d in TARGETS}
    ts = TextSurrogate().fit(texts_tr, {d: tr[d].to_numpy() for d in TARGETS}, sources=tr["source"])  # refit complet
    log(f"substitut textuel : fidélité R² holdout V {text_fidelity['valence']:.3f} / A {text_fidelity['arousal']:.3f}")
    # Méthode 1 du cours : coefficients (explication globale intrinsèque), par langue + marqueurs de groupe
    data["global_coefficients"] = {d: global_coefficients(ts, texts_tr, tr["lang"], d, exclude=guard.names) for d in TARGETS}

    # B1 : word shifts entre périodes consécutives (appliqué au test, inférence seulement)
    te["period"] = (te["year"] // 4 * 4).astype(int)
    shifts = []
    for s in SOURCES:
        g = te[te.source == s]
        periods = [p for p, n in g.groupby("period").size().items() if n >= 1000]
        for a, b in zip(periods[:-1], periods[1:]):
            for dim in TARGETS:
                ws = word_shift(ts, g.loc[g.period == a, "clean_text"], g.loc[g.period == b, "clean_text"], dim,
                                exclude=guard.names)
                shifts.append({"source": s, "target": dim, "period": f"{a}-{a + 3} → {b}-{b + 3}", **ws})
    data["word_shifts"] = shifts
    log(f"word shifts : {len(shifts)} comparaisons")

    # B2 : jetons colorés + comparaison des méthodes sur les exemples
    for e in data["examples"]:
        e["tokens"], e["methods"], e["exact_terms"] = {}, {}, {}
        for dim in TARGETS:
            e["exact_terms"][dim] = exact_terms(ts, e["text"], dim, source=e["source"])  # Méthode 2 du cours
            e["tokens"][dim] = [[t, c] for t, c in ts.word_contributions(e["text"], dim)]
            top = lambda att: sorted(att, key=lambda w: -abs(att[w]))[:5]  # noqa: E731
            ex_, oc_, li_ = exact_by_word(ts, e["text"], dim), occlusion(ts.predict, e["text"], dim), \
                lime_text(ts.predict, e["text"], dim)
            e["methods"][dim] = {m: [[w, att[w]] for w in top(att)] for m, att in
                                 (("exact", ex_), ("occlusion", oc_), ("lime", li_))}

    # B3 : fidélité (compréhensivité) et stabilité des explications locales, sur des textes du test
    bench_texts = te.loc[te["clean_text"].str.split().str.len().between(6, 60), "clean_text"] \
        .sample(120, random_state=SEED).tolist()
    mean_te = {d: float(ts.predict(te["clean_text"].sample(20_000, random_state=SEED))[d].mean()) for d in TARGETS}
    data["explanation_benchmark"] = {d: explanation_benchmark(ts, bench_texts, d, mean_te[d]) for d in TARGETS}
    log("benchmark des explications locales calculé")

    # B4 : tests comportementaux (CheckList) sur le modèle textuel
    data["checklist"] = checklist(ts.predict)
    data["text_surrogate"] = {"fidelity": text_fidelity, "kind": "TF-IDF (words 1-2 + ! ?) + Ridge, fitted on train"}
    log("tests CheckList exécutés")

    # --- A8 : robustesse. Chaque score est dans [0, 1] (plus haut = mieux) et porte sa formule et sa lecture,
    #     affichées telles quelles sur le site ; ``level`` (high / medium / low) fixe la couleur de la jauge.
    robustness = []

    def gauge(name, score, verdict, formula, meaning, detail, good=0.9, ok=0.7):
        level = "high" if score >= good else "medium" if score >= ok else "low"
        robustness.append({"name": name, "score": float(score), "verdict": verdict, "level": level,
                           "formula": formula, "meaning": meaning, "detail": detail})

    for dim in TARGETS:
        b = data["explanation_benchmark"][dim]
        c, ag = b["comprehensiveness"], b["top3_agreement_with_exact"]
        ratio = c["lime"] / c["random"] if c.get("random") else float("nan")
        gauge(f"LIME finds the same key words ({dim})", ag["lime"],
              f"{ag['lime']:.0%} overlap, {ratio:.1f}× better than random words",
              "|top-3 words(LIME) ∩ top-3 words(exact)| / 3",
              "1 = LIME picks the same three words as the exact contributions; 0 = none in common.",
              "On 120 test speeches. Comprehensiveness (ERASER AOPC): how much the score moves when the top words "
              "are deleted, compared with deleting random words. The text model is linear, so LIME and occlusion "
              "are expected to match it; this validates the method, it does not prove faithfulness on a non-linear model.",
              good=0.8, ok=0.6)
    passes = [t["pass_rate"] for t in data["checklist"]]
    gauge("Behavioural tests passed (CheckList)", np.mean(passes),
          f"{sum(p == 1 for p in passes)} of {len(passes)} test suites fully passed",
          "mean over tests of (pairs that move as expected / pairs)",
          "1 = every edited sentence moved the score in the expected direction.",
          "Negation, intensifiers, exclamation marks, and invariance to person names, parties and numbers, "
          "in French and English (see the table below).", good=0.8, ok=0.6)
    # (a) stabilité du classement des familles entre graines / sous-échantillons du train
    for dim in TARGETS:
        ranks = []
        for seed in (1, 2, 3):
            sub = tr.sample(frac=0.6, random_state=seed)
            m = fit_surrogate(sub[cols], sub[dim].to_numpy(), seed=seed, rounds=300)
            ranks.append(family_matrix(shap_values(m, sh[cols])[0], cols).abs().mean())
        rho = np.mean([spearmanr(ranks[i], ranks[j])[0] for i in range(3) for j in range(i + 1, 3)])
        gauge(f"Same drivers when refitted ({dim})", rho,
              "stable" if rho > 0.9 else "moderately stable" if rho > 0.7 else "unstable",
              "mean Spearman ρ between the family rankings of 3 refits",
              "1 = the feature families come out in exactly the same order every time.",
              "Three surrogates fitted on different 60% subsamples of the train with different seeds; their "
              "family importance rankings are compared pairwise.")
    # (b) fidélité du substitut
    for dim in TARGETS:
        f = fidelity[dim]["overall"]
        gauge(f"Surrogate reproduces the model ({dim})", max(f, 0.0),
              "high" if f > 0.8 else "moderate" if f > 0.6 else "low, interpret with care",
              "R² = 1 − Σ(model − surrogate)² / Σ(model − mean)²",
              "1 = the explained surrogate copies the model's scores exactly; SHAP is only as good as this.",
              "Measured on a train holdout grouped by identical text (never seen by the surrogate).",
              good=0.8, ok=0.6)
    # (c) sensibilité « fond vs forme » : tendances INTRA-parlement (moyennes annuelles centrées par parlement),
    #     avec vs sans les contributions de forme ; puis tendance du modèle sans les interjections (≤ 3 mots)
    short = sh["n_words"].to_numpy() <= 3
    for dim in TARGETS:
        F = fam_by_dim[dim]
        fmt = F[[c for c in F.columns if c in FORMAT_FAMILIES]].sum(axis=1).to_numpy()
        pred = models[dim].predict(sh[cols])
        dfp = pd.DataFrame({"source": sh.source.to_numpy(), "year": sh.year.to_numpy(), "with": pred,
                            "without": pred - fmt, "model": sh[dim].to_numpy(), "short": short})
        yearly = dfp.groupby(["source", "year"])[["with", "without"]].mean()
        yc = yearly - yearly.groupby(level=0).transform("mean")  # centré par parlement : seule la tendance compte
        corr = float(np.corrcoef(yc["with"], yc["without"])[0, 1])
        gauge(f"Trend survives removing punctuation & stage directions ({dim})", max(corr, 0.0),
              "trend driven by content" if corr > 0.9 else "format matters" if corr > 0.6 else "trend largely format",
              "corr(yearly trend, yearly trend without format SHAP)",
              "1 = the year-to-year trend is the same once punctuation and chamber reactions are taken out.",
              "Within each parliament (yearly means centred per parliament), so only the trend is compared.")
        yall = dfp.groupby(["source", "year"])["model"].mean()
        ylong = dfp[~dfp.short].groupby(["source", "year"])["model"].mean()
        j = yall.index.intersection(ylong.index)
        a_, b_ = yall[j] - yall[j].groupby(level=0).transform("mean"), ylong[j] - ylong[j].groupby(level=0).transform("mean")
        corr2 = float(np.corrcoef(a_, b_)[0, 1])
        gauge(f"Trend survives removing short interjections ({dim})", max(corr2, 0.0),
              "unchanged without interjections" if corr2 > 0.9 else "interjections shape the trend",
              "corr(yearly trend, yearly trend without speeches of ≤ 3 words)",
              "1 = « Très bien ! » style interjections do not create the trend.",
              "Their frequency changed after 2019 in the Assemblée, so they could fake a change over time.")
    # (d) indépendance à la longueur (consigne des organisateurs : cible non corrélée à la longueur)
    for dim in TARGETS:
        r = float(np.corrcoef(te[dim], te["log_n_words"])[0, 1])
        gauge(f"Score independent of speech length ({dim})", 1 - abs(r),
              "independent" if abs(r) < 0.1 else "length-dependent",
              "1 − |corr(score, log word count)|",
              f"1 = no link with length (here r = {r:+.3f}); the organisers state the target is not length-related.",
              "Computed on all test speeches.")
    # (e) accord entre modèles (si d'autres fichiers sont fournis)
    if args.compare:
        mats = {}
        for dim in TARGETS:
            series = {"current": te.set_index("id")[dim]}
            for pth in args.compare:
                series[pth.stem] = load_predictions(pth).set_index("id")[dim]
            mats[dim] = pd.DataFrame(series).corr().round(3).to_dict()
        data["model_agreement"] = mats
    data["robustness"] = robustness
    log("robustesse calculée")

    # --- A10 : équité à la manière du cours (parité démographique avec Fairlearn ; pas d'étiquettes)
    from src.xai_fairness import NOT_PORTABLE, course_fairness
    from src.xai_fairness import addressee_gender, gender_swap_test
    tag = addressee_gender(te["text_speech"].fillna(""))
    swap = [gender_swap_test(ts.predict, te.loc[(tag == "woman addressed") & (te.lang == lg), "text_speech"].fillna(""), lg)
            for lg in ("fr", "en")]
    for sw in swap:  # l'exemple affiché ne doit nommer personne
        ex = sw.get("largest_example") or {}
        for k in ("before", "after"):
            if k in ex:
                ex[k] = guard.mask(ex[k])
    data["fairness"] = {"comparisons": course_fairness(te), "not_portable": NOT_PORTABLE, "gender_swap": swap,
                        "thresholds": {"strongly_negative_valence_below": 0.40, "highly_aroused_arousal_above": 0.60}}
    log("équité (Fairlearn) calculée")

    # --- méta
    data["meta"] = {"model": args.model_name, "generated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
                    "n_speeches": int(len(te)), "n_train_surrogate": int(len(tr)), "n_shap_rows": int(len(sh)),
                    "parliaments": SOURCES, "years": [int(te.year.min()), int(te.year.max())],
                    "fidelity": {d: fidelity[d]["overall"] for d in TARGETS}, "fidelity_by_source": fidelity,
                    "text_fidelity": text_fidelity,
                    "families": fam_names,
                    "disclaimer": "Experimental results describing a model, not judgements of people."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rnd(data), ensure_ascii=False))
    log(f"écrit {args.out} ({args.out.stat().st_size / 1e6:.2f} Mo)")


if __name__ == "__main__":
    main()
