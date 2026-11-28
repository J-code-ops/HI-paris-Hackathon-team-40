"""Étape 2 — Professeurs T0 et T4 sur train et test, statistiques par chambre, soumissions 1 et 2.

Usage : hackathon-hi/bin/python scripts/02_teachers_t0_t4.py

Sorties :
  work/artifacts/t4_pca_{V,A}.json         ACP ajustée sur le train (réappliquée telle quelle partout)
  work/teachers/{train,test}_{T0,T4}.parquet   colonnes id, V, A (float32)
  work/teachers/stats_t0_t4.csv            moyenne, écart-type, corrélation T0/T4 par split × chambre
  work/submissions/sub01_T0_raw.csv        soumission 1 : T0 brut
  work/submissions/sub02_T0_stretch2.5.csv soumission 2 : T0 étiré ×2,5 autour de sa moyenne, borné dans [0,1]

Pourquoi la soumission 2 : si la métrique est 1−SSE/SST, l'échelle compte (pas seulement le classement).
La moyenne NRC des mots écrase la variance (σ ≈ 0,065 sur [0,1]), alors qu'une note humaine par morceau est
probablement plus dispersée. Comparer 1 et 2 au leaderboard indique donc à la fois la formule du R² (si les deux
scores sont égaux, c'est une corrélation²) et dans quel sens corriger l'échelle (calage p = m + λ·u).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ARTIFACTS, PQ_TEST, PQ_TRAIN, SUBMISSIONS, TEACHERS  # noqa: E402
from src.data import load  # noqa: E402
from src.submission import describe, write_submission  # noqa: E402
from src.teachers import T0_COL, T4_SPEC, OrientedPCA1, t0  # noqa: E402

STRETCH = 2.5


def stats_by_source(split: str, src: pd.Series, T0: pd.DataFrame, T4: pd.DataFrame) -> pd.DataFrame:
    """Moyenne / écart-type de T0 et T4 et corrélation de Pearson T0–T4, par chambre et au total."""
    rows = []
    groups = [("TOUTES", np.ones(len(src), bool))] + [(s, (src == s).to_numpy()) for s in sorted(src.unique())]
    for name, m in groups:
        for d in ("V", "A"):
            a, b = T0[d].to_numpy(np.float64)[m], T4[d].to_numpy(np.float64)[m]
            rows.append({"split": split, "source": name, "dim": d, "n": int(m.sum()),
                         "T0_mean": a.mean(), "T0_std": a.std(), "T4_mean": b.mean(), "T4_std": b.std(),
                         "corr_T0_T4": np.corrcoef(a, b)[0, 1],
                         "T4_out_of_01": float(((b < 0) | (b > 1)).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    t_start = time.time()
    cols = sorted({c for spec in T4_SPEC.values() for c in spec} | set(T0_COL.values()))
    train = load(PQ_TRAIN, ["id", "source"] + cols)
    test = load(PQ_TEST, ["id", "source"] + cols)

    # --- Ajustement unique de l'ACP sur le train, puis application -----------------------------------
    pcas = {}
    for d in ("V", "A"):
        pca = OrientedPCA1.from_spec(d).fit(train)
        pca.save(ARTIFACTS / f"t4_pca_{d}.json")
        pcas[d] = pca
        print(f"[T4-{d}] variance expliquée par la 1re composante : {pca.explained:.3f} ; "
              f"valeurs propres : {np.round(pca.eigenvalues, 3).tolist()}")
        for c, s, w in zip(pca.columns, pca.signs, pca.w):
            print(f"    {'+' if s > 0 else '-'} {c:40s} poids {w:+.3f}")

    # Diagnostic : variante A sans le doublon ctx_high_arousal_fraction (== nrc_A_fraction_above_060).
    spec_nodup = {k: v for k, v in T4_SPEC["A"].items() if k != "ctx_high_arousal_fraction"}
    pca_nodup = OrientedPCA1.from_spec("A", spec_nodup).fit(train)
    r_dup = np.corrcoef(pcas["A"].transform(test), pca_nodup.transform(test))[0, 1]
    print(f"[T4-A] corrélation (test) avec la variante sans doublon : {r_dup:.4f}")

    all_stats = []
    for split, df in (("train", train), ("test", test)):
        T0 = t0(df)
        T4 = pd.DataFrame({"id": df["id"].values, "V": pcas["V"].transform(df), "A": pcas["A"].transform(df)})
        T0.to_parquet(TEACHERS / f"{split}_T0.parquet", index=False)
        T4.to_parquet(TEACHERS / f"{split}_T4.parquet", index=False)
        all_stats.append(stats_by_source(split, df["source"], T0, T4))
        if split == "test":
            T0_test = T0
    stats = pd.concat(all_stats, ignore_index=True)
    stats.to_csv(TEACHERS / "stats_t0_t4.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(stats.to_string(index=False))

    # --- Soumissions 1 et 2 -----------------------------------------------------------------------------
    ids = T0_test["id"].to_numpy()
    v, a = T0_test["V"].to_numpy(np.float64), T0_test["A"].to_numpy(np.float64)
    p1 = SUBMISSIONS / "sub01_T0_raw.csv"
    write_submission(ids, v, a, p1)
    # Étirement autour de la moyenne du test (float64) ; le bornage [0,1] est fait par write_submission.
    p2 = SUBMISSIONS / f"sub02_T0_stretch{STRETCH}.csv"
    sub2 = write_submission(ids, v.mean() + STRETCH * (v - v.mean()), a.mean() + STRETCH * (a - a.mean()), p2)
    clipped = {t: float(((sub2[t] == 0) | (sub2[t] == 1)).mean()) for t in sub2.columns[1:]}
    for p in (p1, p2):
        print(f"[soumission] {p.name} : {describe(p)}")
    print(f"[soumission 2] part des valeurs bornées à 0 ou 1 : {clipped}")
    meta = {"stretch": STRETCH, "center": {"V": v.mean(), "A": a.mean()}, "clipped_fraction": clipped,
            "t4_A_corr_with_nodup_variant": r_dup, "seconds": round(time.time() - t_start, 1)}
    (TEACHERS / "step2_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"durée : {meta['seconds']} s")


if __name__ == "__main__":
    main()
