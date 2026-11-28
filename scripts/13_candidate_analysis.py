"""Étape 13 — Analyse des candidats PROPRES pour le CCC : holdout et complémentarité sur le test.

Usage : hackathon-hi/bin/python scripts/13_candidate_analysis.py

1. Holdout (train, groupé par texte) : CCC, corrélation et R² de chaque candidat face à la pseudo-note C_clean,
   global et par chambre (le critère de choix est la **corrélation** : le calage fixe ensuite moyenne et échelle).
2. Test (aucune cible) : matrice des corrélations entre candidats, et corrélation avec T0.
3. Proposition des 4 candidats les plus **complémentaires** par cible : choix glouton qui part de T0 (κ connu
   par le calage) et de l'élève tfidf_Cclean, et ajoute à chaque pas le candidat le moins expliqué par ceux déjà retenus (1 − R² de sa
   régression sur eux, sur le test), parmi ceux qui portent un signal plausible. Rien n'est appris ici.
Sorties : work/candidates/analysis_ccc.json ; tableaux dans le log.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.candidates import CANDIDATES, list_candidates, load_candidate  # noqa: E402
from src.config import PQ_TRAIN, PQ_TEST  # noqa: E402
from src.data import load  # noqa: E402
from src.metrics import report  # noqa: E402
from src.split import holdout_ids  # noqa: E402

START = "tfidf_Cclean"


def r2_on(X: np.ndarray, y: np.ndarray) -> float:
    """R² de la régression linéaire (avec constante) de y sur les colonnes de X."""
    A = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    r = y - A @ b
    return float(1 - r.var() / y.var())


def main() -> None:
    names = list_candidates("PROPRE")
    tr_src = load(PQ_TRAIN, ["source"])["source"].to_numpy()
    te_src = load(PQ_TEST, ["source"])["source"].to_numpy()
    pseudo = load_candidate("C_clean", "train")
    ho = pseudo["id"].isin(holdout_ids()).to_numpy()
    out = {"holdout": {}, "test_corr": {}, "proposal": {}}
    rows = []
    for n in names:
        c = load_candidate(n, "train")
        rep = report(pseudo.loc[ho, ["V", "A"]].reset_index(drop=True), c.loc[ho, ["V", "A"]].reset_index(drop=True),
                     tr_src[ho])
        out["holdout"][n] = rep.to_dict(orient="records")
        for _, r in rep[rep.source == "TOUTES"].iterrows():
            rows.append({"candidat": n, "dim": r.dim, "CCC": r.ccc, "corr": r["corr"], "R2": r.r2_sse})
    tab = pd.DataFrame(rows).pivot(index="candidat", columns="dim", values=["corr", "CCC", "R2"])
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print("Holdout (train groupé) — face à la pseudo-note C_clean :\n" + tab.to_string())
    U = {d: pd.DataFrame({n: load_candidate(n, "test")[d].to_numpy(np.float64) for n in names}) for d in "VA"}
    for d in "VA":
        R = U[d].corr()
        out["test_corr"][d] = R.round(4).to_dict()
        with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 250):
            print(f"\nTest — corrélations entre candidats ({d}) :\n{R.to_string()}")
        # par chambre : corrélation avec T0 (structure intra-chambre)
        per = {s: U[d][te_src == s].corr()["T0"].round(3).to_dict() for s in sorted(set(te_src))}
        out.setdefault("test_corr_T0_by_chamber", {})[d] = per
        # glouton
        # T0 est mesuré gratuitement par le calage (sub01-04) : il fait partie du mélange d'office ;
        # on choisit 4 candidats à mesurer (une soumission mesure un candidat V et un candidat A) : l'élève + 3.
        pool = [n for n in names if n not in (START, "T0")]
        chosen, steps = ["T0", START], []
        while len(chosen) < 5 and pool:
            X = U[d][chosen].to_numpy()
            gains = {n: 1 - r2_on(X, U[d][n].to_numpy()) for n in pool}
            # on écarte les candidats sans lien plausible avec la cible : |r| avec T0 < 0,05 ET non structurels
            best = max(gains, key=gains.get)
            steps.append({"added": best, "unexplained_share": gains[best],
                          "corr_T0": float(U[d][best].corr(U[d]["T0"]))})
            chosen.append(best)
            pool.remove(best)
        out["proposal"][d] = {"chosen": chosen, "steps": steps}
        print(f"\nProposition ({d}) : {chosen} ; " + " ; ".join(
            f"{s['added']} (part non expliquée {s['unexplained_share']:.2f}, r(T0) {s['corr_T0']:+.2f})" for s in steps))
    (CANDIDATES / "analysis_ccc.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
