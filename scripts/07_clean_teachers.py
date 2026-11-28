"""Étape 7 — Professeurs PROPRES T1best, T5, T6, T2_clean sur train et test ; couverture et corrélation avec T0.

Usage : hackathon-hi/bin/python scripts/07_clean_teachers.py [--workers 12]

- T1best : relu de work/teachers/{split}_T1.parquet (calcul fixe de l'étape 4a, variante sent_neg1_par0 pour V
  et pour A — décision du 28/11).
- T5 (Warriner, anglais), T6 (FAN + Bonin, français) : src/teachers.LexiconTeacher, même découpage.
- T2_clean : TF-IDF + Ridge appris sur EmoBank (une fois, work/artifacts/t2_clean.joblib), appliqué par phrases.
Rien n'est appris sur x_train_final ni sur x_test_final ici : les professeurs sont des calculs fixes ou des
modèles appris sur des données externes ; on les **applique** aux deux jeux.
Sorties : work/teachers/{split}_{T5,T6,T2_clean}.parquet (id, V, A [, coverage, n_found]) ;
work/teachers/clean_teachers_summary.csv (couverture, moyenne, σ, corrélation avec T0, par chambre et split).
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
from src.config import PQ_TEST, PQ_TRAIN, TEACHERS, WORK  # noqa: E402
from src.data import load  # noqa: E402
from src.lexicon import load_fr_norms, load_warriner  # noqa: E402
from src.teachers import T2CleanTeacher, T5Teacher, T6Teacher  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    t_all = time.time()
    log(f"Warriner : {len(load_warriner()):,} mots ; normes FR : {load_fr_norms()[1]}")
    t2 = T2CleanTeacher()
    t = time.time()
    rep = t2.fit(WORK / "external" / "emobank" / "emobank.csv", log)
    timings = {"T2_clean_fit": time.time() - t}
    rows = []
    for split, path in (("train", PQ_TRAIN), ("test", PQ_TEST)):
        df = load(path, ["id", "clean_text", "source", "nrc_V_mean", "nrc_A_mean"])
        t1 = pd.read_parquet(TEACHERS / f"{split}_T1.parquet",
                             columns=["id", "coverage", "V_sent_neg1_par0", "A_sent_neg1_par0"])
        assert (t1["id"].to_numpy() == df["id"].to_numpy()).all()
        teachers = {"T1best": pd.DataFrame({"id": t1["id"], "V": t1["V_sent_neg1_par0"],
                                            "A": t1["A_sent_neg1_par0"], "coverage": t1["coverage"]})}
        for name, tch in (("T5", T5Teacher(args.workers)), ("T6", T6Teacher(args.workers)), ("T2_clean", t2)):
            t = time.time()
            out = tch.score(df)
            timings[f"{name}_{split}"] = time.time() - t
            out.to_parquet(TEACHERS / f"{split}_{name}.parquet", index=False)
            teachers[name] = out
            log(f"[{split}] {name} : {len(df):,} textes en {timings[f'{name}_{split}']:.0f} s")
        for src in ["TOUTES"] + sorted(df["source"].unique()):
            m = np.ones(len(df), bool) if src == "TOUTES" else (df["source"] == src).to_numpy()
            for name, out in teachers.items():
                for d, c0 in (("V", "nrc_V_mean"), ("A", "nrc_A_mean")):
                    x = out[d].to_numpy(np.float64)[m]
                    ok = np.isfinite(x)
                    if ok.sum() < 100:
                        continue
                    y0 = df[c0].to_numpy(np.float64)[m][ok]
                    rows.append({"split": split, "source": src, "teacher": name, "dim": d,
                                 "available": ok.mean(), "mean": x[ok].mean(), "std": x[ok].std(),
                                 "corr_T0": np.corrcoef(x[ok], y0)[0, 1],
                                 "coverage": float(np.nanmean(out["coverage"].to_numpy()[m]))
                                 if "coverage" in out else np.nan})
    s = pd.DataFrame(rows)
    s.to_csv(TEACHERS / "clean_teachers_summary.csv", index=False)
    (TEACHERS / "clean_teachers_meta.json").write_text(json.dumps(
        {"t2_clean_emobank": rep, "fr_norms": load_fr_norms()[1], "timings_s": timings,
         "total_s": time.time() - t_all}, indent=1, default=float))
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format, "display.max_rows", 200):
        log(s.pivot_table(index=["source", "teacher"], columns=["split", "dim"],
                          values=["corr_T0"]).to_string())
        log(s[s.dim == "V"].pivot_table(index=["source", "teacher"], columns="split",
                                        values=["available", "coverage"]).to_string())
    log(f"durée totale {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
