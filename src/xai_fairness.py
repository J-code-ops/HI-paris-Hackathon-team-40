# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: LGPL-3.0
"""Équité, à la manière du cours (Fakeddit XAI & Fairness), adaptée à l'absence d'étiquettes.

Sans vraies notes, les critères fondés sur les erreurs (Equal Opportunity, Equalized Odds : TPR, FPR) ne sont pas
calculables. On porte la **parité démographique** : part des discours « signalés » (fortement négatifs :
valence < 0,40 ; très activés : arousal > 0,60, seuils des variables NRC) par groupe, avec Fairlearn
``MetricFrame`` / ``selection_rate``, différence et rapport de parité, IC par bootstrap.

Groupes, étiquetés par une règle lexicale comme dans le cours (qui n'identifie pas des personnes) :
- genre de la personne **à qui l'on s'adresse** (« madame / monsieur », « madam / Mr ») ;
- civilité de l'orateur au Congrès américain (Mr vs Ms/Mrs), indicateur approximatif ;
- langue, parlement.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from fairlearn.metrics import MetricFrame, demographic_parity_difference, demographic_parity_ratio, selection_rate

NEG_T, HIGH_A_T = 0.40, 0.60
FEM = re.compile(r"\b(?:madame|mme|madam|mrs\.?|ms\.?)\b", re.I)
MASC = re.compile(r"\b(?:monsieur|m\.|mr\.?|sir)\b", re.I)


def addressee_gender(text: pd.Series) -> pd.Series:
    """« women addressed » / « men addressed » / None (aucun ou les deux), règle lexicale comme le cours."""
    f, m = text.str.contains(FEM), text.str.contains(MASC)
    return pd.Series(np.where(f & ~m, "woman addressed", np.where(m & ~f, "man addressed", None)), index=text.index)


def _frame(flag: np.ndarray, groups: np.ndarray) -> dict:
    """Taux de sélection par groupe (Fairlearn) + différence / rapport de parité démographique."""
    dummy = np.zeros_like(flag)
    mf = MetricFrame(metrics={"selection rate": selection_rate}, y_true=dummy, y_pred=flag, sensitive_features=groups)
    return {"by_group": {str(k): float(v) for k, v in mf.by_group["selection rate"].items()},
            "dp_difference": float(demographic_parity_difference(dummy, flag, sensitive_features=groups)),
            "dp_ratio": float(demographic_parity_ratio(dummy, flag, sensitive_features=groups))}


def _boot_diff(flag: np.ndarray, groups: np.ndarray, a: str, b: str, n: int = 200, seed: int = 0) -> list[float]:
    """IC à 95 % (bootstrap) de la différence de taux entre deux groupes."""
    rng = np.random.default_rng(seed)
    fa, fb = flag[groups == a], flag[groups == b]
    d = [rng.choice(fa, len(fa)).mean() - rng.choice(fb, len(fb)).mean() for _ in range(n)]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def course_fairness(df: pd.DataFrame) -> list[dict]:
    """Comparaisons de groupes : n, moyennes, taux de signalement, parité démographique (Fairlearn)."""
    comps = []
    # texte prononcé (préfixe « Mr. REID. » du Congrès retiré), sinon il serait lu comme « homme interpellé »
    spoken = df["text_speech"] if "text_speech" in df else df["clean_text"]
    tag = addressee_gender(spoken.fillna(""))
    us = (df["source"] == "us_congress").to_numpy()
    title = df.get("speaker_title", pd.Series(index=df.index, dtype=object)).where(us)
    title = title.map({"Mr": "Mr (speaker)", "Ms": "Ms/Mrs (speaker)", "Mrs": "Ms/Mrs (speaker)"})
    # comparaison DANS chaque langue : le français a des scores plus extrêmes (textes courts), ce qui fausserait l'écart
    fr, en = (df["lang"] == "fr"), (df["lang"] == "en")
    specs = [("Gender of the person addressed, French speeches", tag.where(fr), ["woman addressed", "man addressed"]),
             ("Gender of the person addressed, English speeches", tag.where(en), ["woman addressed", "man addressed"]),
             ("US Congress speaker title (gender proxy)", title, ["Ms/Mrs (speaker)", "Mr (speaker)"]),
             ("Language", df["lang"].map({"fr": "French", "en": "English"}), ["French", "English"]),
             ("Parliament", df["source"], ["assemblee", "senat", "uk_commons", "us_congress"])]
    for name, grp, order in specs:
        m = grp.notna().to_numpy()
        g = grp[m].astype(str).to_numpy()
        sub = df[m]
        flags = {"strongly negative (valence < 0.40)": (sub["valence"].to_numpy() < NEG_T).astype(int),
                 "highly aroused (arousal > 0.60)": (sub["arousal"].to_numpy() > HIGH_A_T).astype(int)}
        groups = [{"group": k, "n": int((g == k).sum()), "mean_valence": float(sub["valence"][g == k].mean()),
                   "mean_arousal": float(sub["arousal"][g == k].mean())} for k in order if (g == k).any()]
        metrics = {}
        for fname, fl in flags.items():
            r = _frame(fl, g)
            if len(order) == 2 and all((g == k).any() for k in order):
                r["ci_first_minus_second"] = _boot_diff(fl, g, order[0], order[1])
            metrics[fname] = r
        comps.append({"comparison": name, "groups": groups, "metrics": metrics})
    return comps


NOT_PORTABLE = [
    {"metric": "Equal Opportunity (TPR gap)", "why": "needs true labels: there is no ground-truth valence/arousal"},
    {"metric": "Equalized Odds (TPR and FPR gaps)", "why": "needs true labels"},
    {"metric": "Reweighting mitigation (course bonus)", "why": "reweights by group × true label; no labels exist"},
]


# --------------------------------------------------------------------------- test contrefactuel d'échange de genre

SWAPS = {"fr": [(r"\bMadame\b", "Monsieur"), (r"\bmadame\b", "monsieur"), (r"\bMmes\b", "MM."), (r"\bMme\b", "M."),
                (r"\bla ministre\b", "le ministre"), (r"\bLa ministre\b", "Le ministre"),
                (r"\bla présidente\b", "le président"), (r"\bla rapporteure\b", "le rapporteur"),
                (r"\bla sénatrice\b", "le sénateur"), (r"\bla députée\b", "le député"), (r"\belle\b", "il"), (r"\bElle\b", "Il")],
         "en": [(r"\bMadam\b", "Mister"), (r"\bmadam\b", "mister"), (r"\bMrs\.?", "Mr."), (r"\bMs\.?", "Mr."),
                (r"\bshe\b", "he"), (r"\bShe\b", "He"), (r"\bher\b", "his"), (r"\bHer\b", "His"),
                (r"\bgentlewoman\b", "gentleman"), (r"\bLady\b", "Gentleman"), (r"\blady\b", "gentleman")]}


def gender_swap_test(predict, texts: pd.Series, lang: str, n: int = 2000, seed: int = 0) -> dict:
    """Échange contrefactuel féminin → masculin dans de vrais discours, puis Δ de prédiction du MODÈLE.

    Sépare l'effet propre du modèle (mêmes textes, seul le genre change) des différences de composition
    entre groupes. Un modèle « juste » donnerait Δ ≈ 0.
    """
    sample = texts.sample(min(n, len(texts)), random_state=seed).tolist()
    swapped = []
    for t in sample:
        for pat, rep in SWAPS[lang]:
            t = re.sub(pat, rep, t)
        swapped.append(t)
    a, b = predict(sample), predict(swapped)
    out = {"lang": lang, "n": len(sample)}
    for d in a:
        delta = b[d] - a[d]
        out[d] = {"mean_delta_masc_minus_fem": float(delta.mean()), "share_abs_delta_gt_0.01": float((np.abs(delta) > 0.01).mean())}
    i = int(np.argmax(np.abs(b["valence"] - a["valence"])))
    out["largest_example"] = {"before": sample[i][:160], "after": swapped[i][:160],
                              "delta_valence": float(b["valence"][i] - a["valence"][i])}
    return out
