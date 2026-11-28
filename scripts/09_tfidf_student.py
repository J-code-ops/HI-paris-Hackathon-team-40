"""Étape 9 — Élève PROPRE tfidf_<prof> : TF-IDF mots + caractères + 14 variables (A, F, G) + Ridge.

Usage : hackathon-hi/bin/python scripts/09_tfidf_student.py --teacher C_clean [--n-train 0 = tout]
        [--no-tab] [--out work/models/student_tfidf] [--no-register] [--workers 10]

- Entraînement sur le TRAIN seulement, hors holdout (src/split.py : 5 % des textes distincts, groupés).
- Variables tabulaires choisies une fois sur 100 000 textes du train hors holdout (|corrélation| avec la
  pseudo-note), standardisées, masquées sur 20 % des exemples.
- Holdout : R² contre la pseudo-note (toutes lignes et une ligne par texte distinct), avec variables et en
  texte seul, par chambre.
- Temps de prédiction sur 10 000 lignes (CSV brut → CSV) sur CPU, 1 processus (élève CPU : pas de GPU).
- Application au train et au test → candidat tfidf_<prof> (famille 4) ; modèle dans --out/model.joblib.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.candidates import load_candidate, register  # noqa: E402
from src.config import PQ_TEST, PQ_TRAIN, ROOT, WORK  # noqa: E402
from src.data import load  # noqa: E402
from src.metrics import report  # noqa: E402
from src.split import holdout_ids, train_sample  # noqa: E402
from src.student_pipeline import STUDENT_FILE, predict_file  # noqa: E402
from src.tabular import TabularFeatures  # noqa: E402
from src.tfidf_student import TfidfStudent  # noqa: E402


def holdout_report(hold: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """R² par chambre sur toutes les lignes, et sur une ligne par texte distinct (les doublons ne comptent qu'une fois)."""
    rep = report(hold[["V", "A"]], pred[["V", "A"]], hold["source"].to_numpy()).assign(base="lignes")
    first = ~hold["clean_text"].duplicated().to_numpy()
    rep_u = report(hold.loc[first, ["V", "A"]].reset_index(drop=True), pred.loc[first, ["V", "A"]].reset_index(drop=True),
                   hold.loc[first, "source"].to_numpy()).assign(base="textes distincts")
    return pd.concat([rep, rep_u], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="C_clean")
    ap.add_argument("--n-train", type=int, default=0)
    ap.add_argument("--no-tab", action="store_true")
    ap.add_argument("--k-tab", type=int, default=14)
    ap.add_argument("--out", default=str(WORK / "models" / "student_tfidf"))
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--vectorizer", choices=["vocab", "hash"], default="vocab", help="hash = mode économe (C4)")
    ap.add_argument("--min-df", type=int, default=5)
    ap.add_argument("--ridge-tol", type=float, default=1e-4)
    ap.add_argument("--cand-name", default=None, help="nom du candidat (défaut tfidf_<prof>)")
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    allowed = TabularFeatures.allowed_columns(ROOT / "Features_dictionary_EN_FR.xlsx", pq.read_schema(PQ_TRAIN).names)
    train = load(PQ_TRAIN, ["id", "clean_text", "source"] + allowed)
    y = load_candidate(args.teacher, "train")
    assert (y["id"].to_numpy() == train["id"].to_numpy()).all()
    train[["V", "A"]] = y[["V", "A"]].to_numpy()
    is_ho = train["id"].isin(holdout_ids()).to_numpy()
    reservoir = train.loc[~is_ho, "id"].to_numpy()
    tr_ids = reservoir if args.n_train == 0 else train_sample(reservoir, args.n_train)
    tr = train[train["id"].isin(tr_ids)].reset_index(drop=True)
    hold = train[is_ho].reset_index(drop=True)
    log(f"train {len(tr):,} textes ; holdout {len(hold):,} lignes ({hold['clean_text'].nunique():,} textes distincts)")

    tab = None
    if not args.no_tab:
        sel = train[train["id"].isin(train_sample(reservoir, 100_000))]
        tab = TabularFeatures().select(sel, sel[["V", "A"]], allowed, k=args.k_tab).fit(tr)
        log(f"{len(allowed)} variables autorisées (A, F, G) → {len(tab.columns)} retenues : {tab.selection_scores}")
    st = TfidfStudent(vectorizer=args.vectorizer, min_df=args.min_df)
    st.ridge_tol = args.ridge_tol
    info = st.fit(tr, tr[["V", "A"]], tab, mask_prob=0.2, teacher=args.teacher, workers=args.workers, log=log)
    res = {"args": vars(args), "train": info, "tab_columns": tab.columns if tab else []}
    for regime, df in (("avec_variables", hold), ("texte_seul", hold.drop(columns=tab.columns) if tab else None)):
        if df is None:
            continue
        p, inf = st.predict_df(df, workers=args.workers, log=lambda s: None)
        rep = holdout_report(hold, p)
        res[f"holdout_{regime}"] = rep.to_dict(orient="records")
        with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
            log(f"holdout ({regime}) :\n{rep.to_string(index=False)}")
    out_dir = Path(args.out)
    st.save(out_dir / STUDENT_FILE)
    res["model_mb"] = round((out_dir / STUDENT_FILE).stat().st_size / 2 ** 20, 1)

    # temps du contrôle du code : 10 000 lignes brutes du test, CSV → CSV, 1 processus
    sample = WORK / "logs" / "timing_10k.csv"
    load(PQ_TEST).sample(10_000, random_state=0).to_csv(sample, index=False)
    r = predict_file(sample, WORK / "logs" / "timing_10k_pred.csv", "cpu", out_dir, log=log)
    res["timing_10k_cpu"] = r

    if not args.no_register:
        name = args.cand_name or f"tfidf_{args.teacher.replace('_', '')}"
        t = time.time()
        p_tr, _ = st.predict_df(train, workers=args.workers, log=lambda s: None)
        test = load(PQ_TEST, ["id", "clean_text", "source"] + (tab.columns if tab else []))
        p_te, _ = st.predict_df(test, workers=args.workers, log=lambda s: None)
        res["seconds_apply"] = time.time() - t
        tot = pd.DataFrame(res["holdout_avec_variables"])
        tot = tot[(tot.source == "TOUTES") & (tot.base == "lignes")].set_index("dim")["r2_sse"]
        register(name, 4, f"TF-IDF mots 1-2 + caractères 2-5 (+ {len(tab.columns) if tab else 0} variables A/F/G) "
                          f"+ Ridge, entraîné de zéro sur {args.teacher} ({len(tr):,} textes du train) ; R² holdout "
                          f"contre {args.teacher} : V {tot['V']:.3f}, A {tot['A']:.3f}",
                 "aucune à l'inférence (apprend une pseudo-note construite avec NRC, Warriner, FAN/Bonin, EmoBank)",
                 time.time() - t0, p_tr, p_te)
        log(f"candidat {name} enregistré")
    import resource

    res["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)   # pic de RAM
    res["seconds_total"] = round(time.time() - t0, 1)
    (out_dir / "train_report.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"modèle {res['model_mb']} Mo dans {out_dir} ; durée totale {res['seconds_total']} s ; "
        f"pic de RAM {res['max_rss_gb']} Go")


if __name__ == "__main__":
    main()
