# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: LGPL-3.0
"""Explications au niveau des mots pour le site (piste 3) : substitut textuel, word shifts, LIME,
occlusion, fidélité des explications et tests comportementaux (CheckList).

Toutes les méthodes sont indépendantes du modèle (« model-agnostic ») : elles n'ont besoin que d'une fonction
``predict(textes) -> {cible: tableau}``. Tant que l'élève de ``main`` n'est pas disponible localement, on utilise
un **substitut textuel** : TF-IDF (mots 1-2 + « ! ? ») + Ridge, **ajusté sur le TRAIN seulement** pour imiter les
prédictions du modèle final à partir du seul texte (règle 3 du projet). Comme il est linéaire, ses
contributions par mot sont **exactes** : elles servent de référence pour vérifier LIME et l'occlusion.

Références : Ribeiro, Singh & Guestrin (2016) LIME ; Gallagher et al. (2021) Generalized word shift graphs ;
DeYoung et al. (2020) ERASER (compréhensivité) ; Ribeiro et al. (2020) CheckList.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

TOKEN_RE = re.compile(r"(?u)\b\w[\w'\-]*\b|[!?]")
TOKEN_PATTERN = r"(?u)\b\w[\w'\-]*\b|[!?]"


# --------------------------------------------------------------------------- substitut textuel

@dataclass
class TextSurrogate:
    """TF-IDF + Ridge par cible : imite le modèle à partir du texte seul (ajusté sur le train)."""

    min_df: int = 5
    max_features: int = 200_000
    alpha: float = 1.0
    vec: TfidfVectorizer | None = field(default=None, repr=False)
    models: dict = field(default_factory=dict, repr=False)
    level: dict = field(default_factory=dict, repr=False)   # moyenne par parlement et par cible
    overall: dict = field(default_factory=dict, repr=False)

    def fit(self, texts: pd.Series, targets: dict[str, np.ndarray], sources=None) -> "TextSurrogate":
        """Apprend le vocabulaire et un Ridge par cible (train seulement).

        Avec ``sources`` : le Ridge apprend l'écart à la moyenne du parlement (effets INTRA-parlement), pour que
        des mots comme « Mr » ou « monsieur » ne servent pas d'indicateur du parlement (audit XAI, point 2).
        """
        self.vec = TfidfVectorizer(lowercase=True, token_pattern=TOKEN_PATTERN, ngram_range=(1, 2),
                                   min_df=self.min_df, max_features=self.max_features, sublinear_tf=True,
                                   dtype=np.float32)
        X = self.vec.fit_transform(texts.fillna(""))
        src = None if sources is None else np.asarray(sources).astype(str)
        for t, y in targets.items():
            y = np.asarray(y, dtype=np.float64)
            self.overall[t] = float(y.mean())
            if src is not None:
                self.level[t] = {s: float(y[src == s].mean()) for s in np.unique(src)}
                y = y - np.array([self.level[t][s] for s in src])
            else:
                y = y - self.overall[t]
            self.models[t] = Ridge(alpha=self.alpha, solver="sparse_cg").fit(X, y)
        return self

    def transform(self, texts) -> "np.ndarray":
        return self.vec.transform(pd.Series(list(texts)).fillna(""))

    def predict(self, texts, sources=None) -> dict[str, np.ndarray]:
        """Prédiction par cible (bornée à [0, 1]) : niveau du parlement (ou moyenne globale si inconnu) + effet des mots."""
        X = self.transform(texts)
        out = {}
        for t, m in self.models.items():
            base = self.overall[t] if sources is None or not self.level.get(t) else \
                np.array([self.level[t].get(str(s), self.overall[t]) for s in sources])
            out[t] = np.clip(base + m.predict(X), 0, 1)
        return out

    def word_contributions(self, text: str, target: str) -> list[tuple[str, float]]:
        """Contributions exactes (poids × tf-idf) réparties sur les mots du texte, dans l'ordre d'origine.

        Un bigramme donne la moitié de sa contribution à chacun de ses deux mots.
        """
        X = self.transform([text]).tocoo()
        names = self.vec.get_feature_names_out()
        coef = self.models[target].coef_
        per_word: dict[str, float] = {}
        for j, v in zip(X.col, X.data):
            parts = names[j].split(" ")
            for p in parts:
                per_word[p] = per_word.get(p, 0.0) + float(coef[j] * v) / len(parts)
        return [(tok, per_word.get(tok.lower(), 0.0)) for tok in TOKEN_RE.findall(text)]


# --------------------------------------------------------------------------- word shifts (évolution)

def _allowed(names: np.ndarray, exclude: set[str] | None) -> np.ndarray:
    """Masque des termes publiables : aucun de leurs mots n'est un nom de personne (règlement, art. 7bis)."""
    if not exclude:
        return np.ones(len(names), bool)
    return np.array([not any(w in exclude for w in str(t).split()) for t in names])


def word_shift(model: TextSurrogate, texts_a: pd.Series, texts_b: pd.Series, target: str, top: int = 12,
               exclude: set[str] | None = None) -> dict:
    """Décomposition exacte du changement de prédiction moyenne entre deux périodes, mot par mot.

    Pour un modèle linéaire : Δ moyenne = Σ_w coef_w · (tfidf moyen_w(B) − tfidf moyen_w(A)).
    On renvoie les termes qui contribuent le plus à la hausse et à la baisse, avec le sens de leur poids
    (mot positif / négatif) et l'évolution de leur fréquence (plus / moins utilisé). Les termes contenant un mot
    de ``exclude`` (noms de personnes) comptent dans le total mais ne sont jamais affichés.
    """
    Xa, Xb = model.transform(texts_a), model.transform(texts_b)
    ma, mb = np.asarray(Xa.mean(axis=0)).ravel(), np.asarray(Xb.mean(axis=0)).ravel()
    fa, fb = np.asarray((Xa > 0).mean(axis=0)).ravel(), np.asarray((Xb > 0).mean(axis=0)).ravel()
    coef = model.models[target].coef_
    contrib = coef * (mb - ma)
    names = model.vec.get_feature_names_out()
    order = np.argsort(contrib)
    order = order[_allowed(names, exclude)[order]]

    def rows(idx):
        return [{"term": str(names[j]), "contribution": float(contrib[j]), "weight": float(coef[j]),
                 "freq_a": float(fa[j]), "freq_b": float(fb[j])} for j in idx]

    return {"total_change": float(contrib.sum()), "n_a": int(Xa.shape[0]), "n_b": int(Xb.shape[0]),
            "up": rows(order[::-1][:top]), "down": rows(order[:top])}


# --------------------------------------------------------------------------- explications locales

def _words(text: str) -> list[str]:
    """Mots uniques du texte (minuscules), dans l'ordre d'apparition."""
    seen, out = set(), []
    for t in TOKEN_RE.findall(text.lower()):
        if t not in seen:
            seen.add(t); out.append(t)
    return out


def _remove(text: str, words: set[str]) -> str:
    """Texte sans toutes les occurrences des mots donnés."""
    return " ".join(t for t in TOKEN_RE.findall(text) if t.lower() not in words)


def occlusion(predict, text: str, target: str) -> dict[str, float]:
    """Retrait d'un mot à la fois : contribution = f(texte) − f(texte sans le mot)."""
    words = _words(text)
    base = predict([text])[target][0]
    preds = predict([_remove(text, {w}) for w in words])[target]
    return {w: float(base - p) for w, p in zip(words, preds)}


def lime_text(predict, text: str, target: str, n_samples: int = 400, seed: int = 0,
              kernel_width: float = 0.25) -> dict[str, float]:
    """LIME pour le texte (Ribeiro et al. 2016), réimplémenté sans dépendance.

    On masque des sous-ensembles aléatoires de mots, on prédit, puis on ajuste un modèle linéaire pondéré par
    la proximité (noyau exponentiel sur la distance cosinus au texte complet). Les poids = explication locale.
    """
    words = _words(text)
    d = len(words)
    if d == 0:
        return {}
    rng = np.random.default_rng(seed)
    Z = np.ones((n_samples, d), dtype=np.float32)
    for i in range(1, n_samples):
        k = rng.integers(1, d + 1)
        Z[i, rng.choice(d, k, replace=False)] = 0
    texts = [_remove(text, {w for w, z in zip(words, row) if z == 0}) for row in Z]
    y = predict(texts)[target]
    cos = Z.sum(axis=1) / (np.sqrt(np.maximum(Z.sum(axis=1), 1e-9)) * np.sqrt(d))
    w = np.exp(-((1 - cos) ** 2) / kernel_width ** 2)
    reg = Ridge(alpha=1.0).fit(Z, y, sample_weight=w)
    return {wd: float(c) for wd, c in zip(words, reg.coef_)}


def exact_by_word(model: TextSurrogate, text: str, target: str) -> dict[str, float]:
    """Contributions exactes du substitut, agrégées par mot unique."""
    out: dict[str, float] = {}
    for tok, c in model.word_contributions(text, target):
        out[tok.lower()] = out.get(tok.lower(), 0.0) + c
    return out


# --------------------------------------------------------------------------- fidélité et stabilité

def comprehensiveness(predict, text: str, target: str, attributions: dict[str, float], mean_pred: float,
                      k_max: int = 5) -> float:
    """AOPC de compréhensivité (ERASER) : baisse moyenne de l'écart à la moyenne quand on retire les k mots
    jugés les plus importants (k = 1..k_max). Plus c'est grand, plus l'explication est fidèle."""
    base = predict([text])[target][0]
    sign = np.sign(base - mean_pred) or 1.0
    ranked = sorted(attributions, key=lambda w: -sign * attributions[w])
    ks = range(1, min(k_max, len(ranked)) + 1)
    if not ks:
        return 0.0
    preds = predict([_remove(text, set(ranked[:k])) for k in ks])[target]
    return float(np.mean([sign * (base - p) for p in preds]))


def explanation_benchmark(model: TextSurrogate, texts: list[str], target: str, mean_pred: float,
                          lime_seeds: int = 5, seed: int = 0) -> dict:
    """Compare exact / occlusion / LIME / hasard : compréhensivité moyenne, accord avec l'exact, stabilité LIME."""
    rng = np.random.default_rng(seed)
    res = {m: [] for m in ["exact", "occlusion", "lime", "random"]}
    agree = {"occlusion": [], "lime": []}
    stab = []
    for text in texts:
        words = _words(text)
        if len(words) < 4:
            continue
        ex = exact_by_word(model, text, target)
        oc = occlusion(model.predict, text, target)
        limes = [lime_text(model.predict, text, target, seed=s) for s in range(lime_seeds)]
        rnd = {w: float(rng.normal()) for w in words}
        for name, att in (("exact", ex), ("occlusion", oc), ("lime", limes[0]), ("random", rnd)):
            res[name].append(comprehensiveness(model.predict, text, target, att, mean_pred))
        top_ex = set(sorted(ex, key=lambda w: -abs(ex[w]))[:3])
        for name, att in (("occlusion", oc), ("lime", limes[0])):
            agree[name].append(len(top_ex & set(sorted(att, key=lambda w: -abs(att[w]))[:3])) / 3)
        tops = [set(sorted(a, key=lambda w: -abs(a[w]))[:3]) for a in limes]
        stab.append(np.mean([len(tops[i] & tops[j]) / len(tops[i] | tops[j])
                             for i in range(len(tops)) for j in range(i + 1, len(tops))]))
    return {"n_texts": len(res["exact"]),
            "comprehensiveness": {m: float(np.mean(v)) for m, v in res.items() if v},
            "top3_agreement_with_exact": {m: float(np.mean(v)) for m, v in agree.items() if v},
            "lime_top3_stability_jaccard": float(np.mean(stab)) if stab else None}


# --------------------------------------------------------------------------- tests comportementaux (CheckList)

POS_ADJ = {"fr": ["bien", "juste", "utile", "raisonnable", "excellent", "acceptable", "sérieux", "honnête"],
           "en": ["good", "fair", "useful", "reasonable", "excellent", "acceptable", "serious", "honest"]}
NEG_ADJ = {"fr": ["grave", "honteux", "scandaleux", "inacceptable", "faux", "dangereux"],
           "en": ["shameful", "wrong", "dangerous", "unacceptable", "disgraceful", "false"]}
SENTENCES = {"fr": ["Vous ne répondez pas à la question", "Ce texte va trop loin", "Nous voterons contre",
                    "Le gouvernement ment aux Français", "Écoutez-moi"],
             "en": ["You are not answering the question", "This bill goes too far", "We will vote against it",
                    "The government is misleading the public", "Listen to me"]}
NAMES = {"fr": ["Dupont", "Martin", "Bernard", "Durand", "Lefèvre"], "en": ["Smith", "Jones", "Brown", "Taylor", "Wilson"]}
PARTIES = {"fr": ["socialiste", "LR", "RN", "écologiste", "communiste", "centriste"],
           "en": ["Labour", "Conservative", "Liberal Democrat", "Democratic", "Republican"]}


def _pairs():
    """Construit les paires de phrases de chaque test, avec l'attente associée."""
    tests = []
    for lg in ("fr", "en"):
        neg = (lambda a: f"Ce n'est pas {a}.") if lg == "fr" else (lambda a: f"This is not {a}.")
        aff = (lambda a: f"C'est {a}.") if lg == "fr" else (lambda a: f"This is {a}.")
        very = (lambda a: f"C'est très {a}.") if lg == "fr" else (lambda a: f"This is very {a}.")
        tests.append(("Negation flips a positive word", "valence", "decrease", lg, [(aff(a), neg(a)) for a in POS_ADJ[lg]]))
        tests.append(("Negation softens a negative word", "valence", "increase", lg, [(aff(a), neg(a)) for a in NEG_ADJ[lg]]))
        tests.append(("Intensifier makes a negative word more negative", "valence", "decrease", lg,
                      [(aff(a), very(a)) for a in NEG_ADJ[lg]]))
        bang = (lambda s: f"{s} !") if lg == "fr" else (lambda s: f"{s}!")
        tests.append(("Exclamation mark raises arousal", "arousal", "increase", lg, [(f"{s}.", bang(s)) for s in SENTENCES[lg]]))
        nm = (lambda n: f"Monsieur {n} a raison.") if lg == "fr" else (lambda n: f"Mr {n} is right.")
        tests.append(("Changing a person's name changes nothing", "both", "invariant", lg,
                      [(nm(NAMES[lg][0]), nm(n)) for n in NAMES[lg][1:]]))
        pt = (lambda p: f"Le groupe {p} soutient ce texte.") if lg == "fr" else (lambda p: f"The {p} party supports this bill.")
        tests.append(("Changing the party changes nothing", "both", "invariant", lg,
                      [(pt(PARTIES[lg][0]), pt(p)) for p in PARTIES[lg][1:]]))
        nb = (lambda n: f"Le budget augmente de {n} millions.") if lg == "fr" else (lambda n: f"The budget rises by {n} million.")
        tests.append(("Changing a number changes nothing", "both", "invariant", lg, [(nb(10), nb(n)) for n in (50, 200, 999)]))
    return tests


def checklist(predict, tol: float = 0.01) -> list[dict]:
    """Exécute les tests : directionnels (baisse / hausse attendue) et d'invariance (|Δ| < tol)."""
    out = []
    for name, target, expect, lg, pairs in _pairs():
        a = predict([p[0] for p in pairs]); b = predict([p[1] for p in pairs])
        dims = ["valence", "arousal"] if target == "both" else [target]
        deltas = {d: b[d] - a[d] for d in dims}
        if expect == "decrease":
            ok = deltas[dims[0]] < 0
        elif expect == "increase":
            ok = deltas[dims[0]] > 0
        else:
            ok = np.all([np.abs(deltas[d]) < tol for d in dims], axis=0)
        out.append({"test": name, "lang": lg, "target": target, "expectation": expect, "n": len(pairs),
                    "pass_rate": float(np.mean(ok)), "mean_delta": {d: float(deltas[d].mean()) for d in dims},
                    "examples": [{"before": pairs[i][0], "after": pairs[i][1],
                                  "delta": {d: float(deltas[d][i]) for d in dims}, "pass": bool(ok[i])}
                                 for i in range(min(3, len(pairs)))]})
    return out


# --------------------------------------------------------------------------- méthodes du cours (Fakeddit XAI)

GROUP_MARKERS = {"fr": ["monsieur", "madame", "ministre", "socialiste", "lr", "rn", "communiste", "écologiste", "gauche", "droite"],
                 "en": ["mr", "mrs", "ms", "madam", "sir", "labour", "conservative", "republican", "democrat", "democratic"]}


def global_coefficients(model: TextSurrogate, texts: pd.Series, lang: pd.Series, target: str, top: int = 12,
                        exclude: set[str] | None = None) -> dict:
    """Méthode 1 du cours (explication GLOBALE, intrinsèque) : les plus grands coefficients positifs et négatifs.

    Le vocabulaire mélange français et anglais : chaque terme est attribué à la langue où il apparaît le plus
    (fréquence documentaire sur le train), puis on liste les extrêmes par langue, plus des marqueurs de groupe
    choisis (civilités, partis), comme les marqueurs de genre du cours. Les termes contenant un nom de personne
    (``exclude``) ne sont pas listés.
    """
    names = model.vec.get_feature_names_out()
    coef = pd.Series(model.models[target].coef_, index=names)
    X = model.transform(texts)
    df_lang = {}
    for lg in ("fr", "en"):
        m = (lang == lg).to_numpy()
        df_lang[lg] = np.asarray((X[m] > 0).mean(axis=0)).ravel() if m.any() else np.zeros(len(names))
    term_lang = np.where(df_lang["fr"] >= df_lang["en"], "fr", "en")
    out = {"intercept": float(model.models[target].intercept_)}
    for lg in ("fr", "en"):
        c = coef[(term_lang == lg) & _allowed(names, exclude)]
        out[lg] = {"positive": [[k, float(v)] for k, v in c.nlargest(top).items()],
                   "negative": [[k, float(v)] for k, v in c.nsmallest(top).items()],
                   "markers": [[k, float(coef[k])] for k in GROUP_MARKERS[lg] if k in coef.index]}
    return out


def exact_terms(model: TextSurrogate, text: str, target: str, top: int = 10, source: str | None = None) -> dict:
    """Méthode 2 du cours (explication LOCALE exacte) : c_j = w_j · x_j pour chaque terme présent ;
    ordonnée à l'origine + Σ c_j = score du modèle linéaire (avant bornage à [0, 1])."""
    X = model.transform([text]).tocoo()
    names = model.vec.get_feature_names_out()
    coef = model.models[target].coef_
    contrib = pd.Series({names[j]: float(coef[j] * v) for j, v in zip(X.col, X.data)}, dtype=float)
    # ordonnée = niveau du parlement (ou moyenne globale) + constante du Ridge, pour que ordonnée + Σ c_j = score
    lvl = model.level.get(target, {}).get(source, model.overall.get(target, 0.0)) if source else model.overall.get(target, 0.0)
    b = float(model.models[target].intercept_) + float(lvl)
    ordered = contrib.reindex(contrib.abs().sort_values(ascending=False).index) if len(contrib) else contrib
    return {"intercept": b, "score": b + float(contrib.sum()), "n_terms": int(len(contrib)),
            "terms": [[k, float(v)] for k, v in ordered.head(top).items()],
            "rest": float(contrib.sum() - ordered.head(top).sum()) if len(contrib) else 0.0}
