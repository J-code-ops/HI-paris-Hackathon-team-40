"""[HISTORIQUE — holdout et pool d'avant le 28/11] Étape 3a — Benchmark élève « léger » : TF-IDF mots + caractères + Ridge (CPU), cible = pseudo-note T4.

Usage : hackathon-hi/bin/python scripts/03a_tfidf_ridge.py [--sizes 50000 200000 600000]

But : mesurer quelle part de la pseudo-note est apprenable à partir du TEXTE SEUL avec un modèle linéaire
rapide. C'est la référence plancher pour XLM-R (étape 3b) : si XLM-R ne fait pas nettement mieux, son coût
n'est pas justifié.

Choix :
- Mots (1-2 grammes) + caractères `char_wb` (2-5 grammes). Les caractères captent la morphologie (FR/EN mélangés,
  flexions) et la ponctuation collée aux mots (« ! » très présent en France). `char_wb` (n-grammes limités aux
  frontières de mots) plutôt que `char` : moins de n-grammes inutiles à cheval sur deux mots, matrice plus petite.
- Minuscules partout (lowercase=True) : la casse est peu informative ici, et la conserver doublerait le
  vocabulaire, donc la mémoire.
- sublinear_tf (1 + log tf) : les discours longs (UK/US) ne dominent pas par simple répétition.
- Vocabulaire plafonné (300 k + 300 k) et float32 : la matrice creuse de ~1 M textes × n-grammes caractères
  dépasse sinon la RAM (39 Go). D'où une courbe d'apprentissage sur plusieurs tailles plutôt qu'un seul
  ajustement sur 1,18 M textes ; la taille 200 000 est la même que pour XLM-R (comparaison à données égales).
- Le TF-IDF est ajusté sur l'échantillon d'entraînement seulement, puis appliqué au holdout (règle du projet).
- Ridge multi-sortie (V et A ensemble), solveur lsqr (même R² que sparse_cg à 1e-4 près, 1,6× plus rapide) ; alpha choisi sur 10 % de l'échantillon d'entraînement (pas sur le
  holdout, qui reste intact pour la mesure finale).

Sorties : work/benchmarks/tfidf_ridge.json (+ tableau R² par chambre dans le log).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import WORK  # noqa: E402
from src.data import load_pool  # noqa: E402
from src.metrics import r2_sse, report  # noqa: E402
from src.split import holdout_ids, train_sample  # noqa: E402

OUT = WORK / "benchmarks"
OUT.mkdir(exist_ok=True)
ALPHAS = [0.5, 1.0, 2.0, 4.0, 8.0]


def make_vectorizers():
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=300_000,
                           sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b|[!?…]")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=300_000,
                           sublinear_tf=True, dtype=np.float32)
    return word, char


def fit_transform(texts_fit: pd.Series, texts_apply: list[pd.Series]):
    """Ajuste les deux TF-IDF sur texts_fit et renvoie (X_fit, [X_apply...])."""
    word, char = make_vectorizers()
    Xf = sp.hstack([word.fit_transform(texts_fit), char.fit_transform(texts_fit)], format="csr")
    Xa = [sp.hstack([word.transform(t), char.transform(t)], format="csr") for t in texts_apply]
    return Xf, Xa


def run_size(pool: pd.DataFrame, tr_ids: np.ndarray, ho: pd.DataFrame, log) -> dict:
    t0 = time.time()
    tr = pool.loc[pool["id"].isin(tr_ids)].reset_index(drop=True)
    rng = np.random.default_rng(0)
    is_val = rng.random(len(tr)) < 0.10
    fit, val = tr[~is_val], tr[is_val]

    # 1) choix d'alpha : TF-IDF ajusté sur `fit`, évalué sur `val`
    Xf, (Xv,) = fit_transform(fit["clean_text"], [val["clean_text"]])
    yf, yv = fit[["V", "A"]].to_numpy(np.float64), val[["V", "A"]].to_numpy(np.float64)
    ymu = yf.mean(0)
    scores = {}
    for a in ALPHAS:
        m = Ridge(alpha=a, solver="lsqr", fit_intercept=False, tol=1e-4).fit(Xf, yf - ymu)
        pv = m.predict(Xv) + ymu
        scores[a] = float(np.mean([r2_sse(yv[:, k], pv[:, k]) for k in range(2)]))
        log(f"    alpha={a}: R² val moyen {scores[a]:.4f}")
    best = max(scores, key=scores.get)
    t_select = time.time() - t0

    # 2) réajustement sur tout l'échantillon avec le meilleur alpha, évaluation sur le holdout
    t1 = time.time()
    Xtr, (Xho,) = fit_transform(tr["clean_text"], [ho["clean_text"]])
    y = tr[["V", "A"]].to_numpy(np.float64)
    ymu = y.mean(0)
    model = Ridge(alpha=best, solver="lsqr", fit_intercept=False, tol=1e-4).fit(Xtr, y - ymu)
    t_fit = time.time() - t1
    t2 = time.time()
    p = model.predict(Xho) + ymu
    t_pred = time.time() - t2
    rep = report(ho[["V", "A"]], pd.DataFrame(p, columns=["V", "A"]), ho["source"].to_numpy())
    return {"n_train": len(tr), "best_alpha": best, "val_scores": scores, "n_features": Xtr.shape[1],
            "nnz_per_row": float(Xtr.nnz / Xtr.shape[0]), "seconds_alpha_selection": round(t_select, 1),
            "seconds_fit": round(t_fit, 1), "seconds_predict_holdout": round(t_pred, 1),
            "holdout": rep.to_dict(orient="records")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50_000, 200_000, 600_000])
    ap.add_argument("--teacher", default="T4")
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731

    pool = load_pool(args.teacher)
    ho_ids = holdout_ids(pool["id"].to_numpy())
    is_ho = pool["id"].isin(ho_ids).to_numpy()
    ho = pool[is_ho].reset_index(drop=True)
    pool_ids = pool.loc[~is_ho, "id"].to_numpy()
    log(f"corpus {len(pool):,} textes, holdout {len(ho):,}, réservoir d'entraînement {len(pool_ids):,}")

    results = {"teacher": args.teacher, "sizes": {}}
    for n in args.sizes:
        log(f"[TF-IDF+Ridge] n={n:,}")
        res = run_size(pool, train_sample(pool_ids, n), ho, log)
        results["sizes"][n] = res
        tab = pd.DataFrame(res["holdout"])
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
            log(tab.to_string(index=False))
        log(f"  alpha={res['best_alpha']} ; {res['n_features']:,} variables ; {res['nnz_per_row']:.0f} non-zéros/texte ; "
            f"ajustement {res['seconds_fit']} s ; prédiction holdout {res['seconds_predict_holdout']} s")
        (OUT / f"tfidf_ridge_{args.teacher}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
