"""Étape 8 — Combinaison PROPRE des professeurs (ajustée sur le TRAIN) : C_clean et C_eq_clean.

Usage : hackathon-hi/bin/python scripts/08_combine_clean.py

1. Professeurs : un seul représentant NRC (T0 : ancre, présent partout) + T5 (EN) + T2_clean (EN) + T6 (FR).
2. AnchoredFactorCombiner (src/factor.py) ajusté sur le train → C_clean ; EqualCombiner → C_eq_clean.
   Variante de contrôle : ancre T1best au lieu de T0 (rapportée, non enregistrée).
3. Contrôles :
   - analyse factorielle sklearn (standardisée) sur les lignes anglaises complètes : mêmes fiabilités que la
     forme fermée ;
   - modèle à 4 professeurs {T0, T1best, T5, T2_clean} en anglais : mesure de la corrélation d'erreurs NRC/NRC ;
   - sur le TEST, **sans rien réajuster** : distribution des notes, fiabilités par chambre recalculées sur le
     test (diagnostic seulement) comparées à celles du train.
Sorties : work/artifacts/{c_clean,c_eq_clean}.json ; work/teachers/combination_clean_report.json ;
candidats C_clean, C_eq_clean et T1best (variante sent_neg1_par0 pour V et A) dans work/candidates/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.candidates import register  # noqa: E402
from src.config import ARTIFACTS, PQ_TEST, PQ_TRAIN, TEACHERS  # noqa: E402
from src.data import load  # noqa: E402
from src.factor import AnchoredFactorCombiner, EqualCombiner, fit_one_factor  # noqa: E402
from src.teachers import language  # noqa: E402

NRC_RES = "NRC VAD v2.1 (+ traduction FR de la v1) — non commercial, non redistribuable"
RES = (f"{NRC_RES} ; Warriner 2013 (recherche, citation) ; FAN 2014 + Bonin 2018 (recherche, citation) ; "
       "EmoBank (CC-BY-SA 4.0)")


def teachers_table(split: str) -> pd.DataFrame:
    """Une ligne par texte : id, source, lang, puis {V,A}_{T0,T1best,T5,T6,T2_clean}."""
    path = PQ_TRAIN if split == "train" else PQ_TEST
    df = load(path, ["id", "source", "nrc_V_mean", "nrc_A_mean"])
    out = pd.DataFrame({"id": df["id"].to_numpy(), "source": df["source"].to_numpy(),
                        "V_T0": df["nrc_V_mean"].to_numpy(np.float64), "A_T0": df["nrc_A_mean"].to_numpy(np.float64)})
    t1 = pd.read_parquet(TEACHERS / f"{split}_T1.parquet", columns=["id", "V_sent_neg1_par0", "A_sent_neg1_par0"])
    assert (t1["id"].to_numpy() == out["id"].to_numpy()).all()
    out["V_T1best"], out["A_T1best"] = t1["V_sent_neg1_par0"].to_numpy(np.float64), t1["A_sent_neg1_par0"].to_numpy(np.float64)
    for name in ("T5", "T6", "T2_clean"):
        t = pd.read_parquet(TEACHERS / f"{split}_{name}.parquet", columns=["id", "V", "A"])
        assert (t["id"].to_numpy() == out["id"].to_numpy()).all()
        out[f"V_{name}"], out[f"A_{name}"] = t["V"].to_numpy(np.float64), t["A"].to_numpy(np.float64)
    out["lang"] = language(out["source"])
    return out


def per_chamber_check(df: pd.DataFrame, comb: AnchoredFactorCombiner, C: dict) -> list[dict]:
    """Par chambre : moyenne/σ de C, fiabilité attendue moyenne (paramètres du train), et fiabilités ρ² des
    professeurs **recalculées sur ces données** (diagnostic seulement, rien n'est réutilisé)."""
    rows = []
    rel = comb.row_reliability(df, df["lang"].to_numpy())
    for src in sorted(df["source"].unique()):
        m = (df["source"] == src).to_numpy()
        sub = df[m]
        lang = sub["lang"].iloc[0]
        for d in ("V", "A"):
            P = comb.params[d][lang]
            X = sub[[f"{d}_{c}" for c in P["teachers"]]].to_numpy(np.float64)
            X = X[np.isfinite(X).all(1)]
            Cv = np.cov(X, rowvar=False)
            if lang == "fr":       # 2 professeurs : on garde ψ_T0 anglais du train (hypothèse d'identification)
                vF = Cv[0, 0] - comb.params[d]["en"]["psi"][0]
                b = np.array([1.0, Cv[0, 1] / vF])
            else:
                vF = Cv[0, 1] * Cv[0, 2] / Cv[1, 2]
                b = np.array([1.0, Cv[1, 2] / Cv[0, 2], Cv[1, 2] / Cv[0, 1]])
            rho = b ** 2 * vF / np.diag(Cv)
            rows.append({"source": src, "dim": d, "C_mean": float(np.mean(C[d][m])), "C_std": float(np.std(C[d][m])),
                         "T0_std": float(sub[f"{d}_T0"].std()), "rel_mean": float(np.nanmean(rel[d][m])),
                         "rho2_here": " / ".join(f"{r:.3f}" for r in rho),
                         "rho2_train": " / ".join(f"{r:.3f}" for r in P["rho2"]),
                         "corr_C_T0": float(np.corrcoef(C[d][m], sub[f"{d}_T0"])[0, 1])})
    return rows


def main() -> None:
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    tr, te = teachers_table("train"), teachers_table("test")
    report: dict = {}

    # 1) combinaison principale (ancre T0), ajustée sur le train
    comb = AnchoredFactorCombiner("T0").fit(tr, tr["lang"].to_numpy())
    eq = EqualCombiner("T0").fit(tr, tr["lang"].to_numpy())
    (ARTIFACTS / "c_clean.json").write_text(json.dumps(comb.as_dict(), indent=1))
    (ARTIFACTS / "c_eq_clean.json").write_text(json.dumps(eq.as_dict(), indent=1))
    report["C_clean"] = comb.as_dict()
    for d in ("V", "A"):
        for g in ("en", "fr"):
            p = comb.params[d][g]
            log(f"[C_clean] {d}/{g} : professeurs {p['teachers']} ; ρ² {np.round(p['rho2'], 3).tolist()} ; "
                f"parts {np.round(p['weights_norm'], 3).tolist()} ; ρ² combiné {p['composite_rho2']:.3f} (n={p['n']:,})")

    # 2) contrôles : sklearn sur l'anglais, ancre T1best, modèle à 4 professeurs
    for d in ("V", "A"):
        X = tr.loc[tr.lang == "en", [f"{d}_T0", f"{d}_T5", f"{d}_T2_clean"]].to_numpy()
        X = X[np.isfinite(X).all(1)]
        of = fit_one_factor(X, ["T0", "T5", "T2_clean"])
        report[f"sklearn_en_{d}"] = of.as_dict()
        log(f"[contrôle sklearn] {d}/en : ρ² {np.round(of.rho2, 3).tolist()} (forme fermée "
            f"{np.round(comb.params[d]['en']['rho2'], 3).tolist()})")
        X4 = tr.loc[tr.lang == "en", [f"{d}_T0", f"{d}_T1best", f"{d}_T5", f"{d}_T2_clean"]].to_numpy()
        X4 = X4[np.isfinite(X4).all(1)]
        of4 = fit_one_factor(X4, ["T0", "T1best", "T5", "T2_clean"])
        z = (X4 - X4.mean(0)) / X4.std(0)
        R = np.corrcoef(z, rowvar=False)
        resid = R - np.outer(of4.loadings, of4.loadings)
        np.fill_diagonal(resid, 0)
        report[f"fa4_en_{d}"] = {**of4.as_dict(), "max_abs_residual_corr": float(np.abs(resid).max()),
                                 "resid_T0_T1best": float(resid[0, 1])}
        log(f"[contrôle 4 professeurs] {d}/en : ρ² {np.round(of4.rho2, 3).tolist()} ; corrélation résiduelle "
            f"T0–T1best {resid[0, 1]:+.3f} (max |résidu| {np.abs(resid).max():.3f})")
    alt = AnchoredFactorCombiner("T1best").fit(tr, tr["lang"].to_numpy())
    report["anchor_T1best"] = alt.as_dict()
    for d in ("V", "A"):
        log(f"[ancre T1best] {d} : ρ² combiné en {alt.params[d]['en']['composite_rho2']:.3f} / "
            f"fr {alt.params[d]['fr']['composite_rho2']:.3f} (ancre T0 : {comb.params[d]['en']['composite_rho2']:.3f}"
            f" / {comb.params[d]['fr']['composite_rho2']:.3f})")

    # 3) application (train et test), candidats
    out = {}
    for split, df in (("train", tr), ("test", te)):
        C = comb.transform(df, df["lang"].to_numpy())
        E = eq.transform(df, df["lang"].to_numpy())
        for k, v in (("C", C), ("E", E)):
            for d in ("V", "A"):
                assert np.isfinite(v[d]).all(), f"{split}/{k}/{d} : valeurs manquantes"
        out[split] = (C, E)
    for name, k, desc in (
            ("C_clean", 0, "Modèle à un facteur ancré sur T0, par langue : EN {T0, T5, T2_clean}, FR {T0, T6} "
                           "(ψ_T0 commun), poids de Bartlett recalculés selon les professeurs présents"),
            ("C_eq_clean", 1, "Moyenne simple des professeurs standardisés disponibles, par langue "
                              "(EN {T0, T5, T2_clean}, FR {T0, T6}), échelle de T0")):
        register(name, 3, desc, RES, time.time() - t0,
                 pd.DataFrame({"id": tr["id"], "V": out["train"][k]["V"], "A": out["train"][k]["A"]}),
                 pd.DataFrame({"id": te["id"], "V": out["test"][k]["V"], "A": out["test"][k]["A"]}))
    register("T1best", 2, "NRC VAD v2.1 par phrases sur le texte original, négation, sans parenthèses "
                          "(sent_neg1_par0, V et A)", NRC_RES, 33.0,
             tr[["id"]].assign(V=tr["V_T1best"], A=tr["A_T1best"]),
             te[["id"]].assign(V=te["V_T1best"], A=te["A_T1best"]))

    # 4) contrôle sur le test sans réajustement
    chk = []
    for split, df in (("train", tr), ("test", te)):
        for r in per_chamber_check(df, comb, out[split][0]):
            chk.append({"split": split, **r})
    chk = pd.DataFrame(chk)
    report["check_per_chamber"] = chk.to_dict(orient="records")
    corr = {}
    for split, df in (("train", tr), ("test", te)):
        C, E = out[split]
        corr[split] = {d: float(np.corrcoef(C[d], E[d])[0, 1]) for d in "VA"}
    report["corr_C_clean_C_eq_clean"] = corr
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        log(chk.to_string(index=False))
    log(f"r(C_clean, C_eq_clean) : {corr}")
    (TEACHERS / "combination_clean_report.json").write_text(json.dumps(report, indent=1, default=float))
    log(f"durée {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
