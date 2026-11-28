"""Étape 14 — T7 « intensité » (sans lexique, texte brut seul) : ajustement sur le train, candidat T7.

Usage : hackathon-hi/bin/python scripts/14_t7_intensity.py [--workers 12]
Rapporte : charges de l'ACP, part de variance, corrélation avec T0_A et avec la pseudo-note C_clean-A, en français
et en anglais séparément (train et test). Sauvegarde work/artifacts/t7.json ; candidat T7 (V = A = T7, échelle
z : le calage CCC fixe moyenne et écart-type).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.candidates import load_candidate, register  # noqa: E402
from src.config import ARTIFACTS, PQ_TEST, PQ_TRAIN  # noqa: E402
from src.data import load  # noqa: E402
from src.intensity import COMPONENTS, IntensityT7  # noqa: E402
from src.teachers import language  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    t0 = time.time()
    tr = load(PQ_TRAIN, ["id", "clean_text", "source", "date", "nrc_A_mean"])
    te = load(PQ_TEST, ["id", "clean_text", "source", "date", "nrc_A_mean"])
    Ltr, Lte = IntensityT7.raw(tr, args.workers), IntensityT7.raw(te, args.workers)
    print(f"composantes brutes : {time.time() - t0:.0f} s")
    eq = IntensityT7("equal").fit(tr, tr["nrc_A_mean"].to_numpy(), L=Ltr)
    eq.save(ARTIFACTS / "t7eq.json")
    e_tr, e_te = eq.transform(tr, L=Ltr), eq.transform(te, L=Lte)
    register("T7eq", 1, "Intensité sans lexique : somme des 6 z-scores par chambre (« ! », « ? », majuscules, "
                        "répétitions, intensificateurs, interruptions)", "aucune", time.time() - t0,
             pd.DataFrame({"id": tr["id"], "V": e_tr, "A": e_tr}), pd.DataFrame({"id": te["id"], "V": e_te, "A": e_te}))
    t7 = IntensityT7().fit(tr, tr["nrc_A_mean"].to_numpy(), L=Ltr)
    t7.save(ARTIFACTS / "t7.json")
    s_tr, s_te = t7.transform(tr, L=Ltr), t7.transform(te, L=Lte)
    print("charges :", t7.report["loadings"], f"; variance expliquée {t7.report['explained']:.3f}")
    rep = {"loadings": t7.report["loadings"], "explained": t7.report["explained"], "corr": []}
    for split, df, s, L in (("train", tr, s_tr, Ltr), ("test", te, s_te, Lte)):
        cA = load_candidate("C_clean", split)["A"].to_numpy()
        lang = language(df["source"])
        for g in ("fr", "en", "toutes"):
            m = np.ones(len(df), bool) if g == "toutes" else lang == g
            row = {"split": split, "langue": g, "r_T0_A": float(np.corrcoef(s[m], df["nrc_A_mean"].to_numpy()[m])[0, 1]),
                   "r_C_clean_A": float(np.corrcoef(s[m], cA[m])[0, 1])}
            for j, c in enumerate(COMPONENTS):          # corrélation de chaque composante (log) avec T0_A
                x = L[m, j]
                row[f"r_{c}_T0A"] = float(np.corrcoef(x, df["nrc_A_mean"].to_numpy()[m])[0, 1]) if x.std() > 0 else 0.0
            rep["corr"].append(row)
    tab = pd.DataFrame(rep["corr"])
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print(tab.to_string(index=False))
    (ARTIFACTS / "t7_report.json").write_text(json.dumps(rep, indent=1))
    register("T7", 1, "Intensité sans lexique (texte brut) : ACP de 6 z-scores par chambre — « ! », « ? », majuscules, "
                      "répétitions, intensificateurs (liste courte), interruptions ; orientée vers T0_A",
             "aucune (liste courte de mots écrite par nous)", time.time() - t0,
             pd.DataFrame({"id": tr["id"], "V": s_tr, "A": s_tr}), pd.DataFrame({"id": te["id"], "V": s_te, "A": s_te}))
    print(f"durée {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
