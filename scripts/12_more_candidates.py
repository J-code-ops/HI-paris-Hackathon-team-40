"""Étape 12 — Candidats complémentaires pour le mélange CCC : T56 (lexiques humains non NRC), S_fr, S_proc.

Usage : hackathon-hi/bin/python scripts/12_more_candidates.py

- T56 : T5 (Warriner) sur les textes anglais, T6 (FAN + Bonin) sur les textes français ; chaque partie est
  standardisée par langue (moyenne/écart-type **du train**) puis ramenée à l'échelle de T0 de la langue (train) ;
  texte sans mot reconnu → moyenne de la langue (z = 0). Pourquoi : un candidat défini partout, porteur d'un
  signal lexical humain indépendant de NRC.
- S_fr, S_proc : src/structural.py (aucun apprentissage).
Les paramètres de standardisation de T56 sont sauvegardés (work/artifacts/t56.json).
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
from src.structural import structural_scores  # noqa: E402
from src.teachers import language  # noqa: E402

RES = "Warriner 2013 ; FAN 2014 + Bonin 2018 (recherche, citation, non redistribués)"


def main() -> None:
    t0 = time.time()
    data, par = {}, {}
    for split, path in (("train", PQ_TRAIN), ("test", PQ_TEST)):
        df = load(path, ["id", "source", "clean_text", "nrc_V_mean", "nrc_A_mean"])
        df["lang"] = language(df["source"])
        for n in ("T5", "T6"):
            t = pd.read_parquet(TEACHERS / f"{split}_{n}.parquet", columns=["V", "A"])
            df[f"V_{n}"], df[f"A_{n}"] = t["V"].to_numpy(np.float64), t["A"].to_numpy(np.float64)
        data[split] = df
    tr = data["train"]
    for d, c0 in (("V", "nrc_V_mean"), ("A", "nrc_A_mean")):
        for g, n in (("en", "T5"), ("fr", "T6")):
            m = (tr["lang"] == g).to_numpy()
            x = tr.loc[m, f"{d}_{n}"].to_numpy()
            par[f"{d}_{g}"] = {"teacher": n, "mu": float(np.nanmean(x)), "sd": float(np.nanstd(x)),
                               "t0_mu": float(tr.loc[m, c0].mean()), "t0_sd": float(tr.loc[m, c0].std())}
    (ARTIFACTS / "t56.json").write_text(json.dumps(par, indent=1))
    out = {}
    for split, df in data.items():
        res = {"id": df["id"].to_numpy()}
        for d in "VA":
            v = np.empty(len(df))
            for g in ("en", "fr"):
                p = par[f"{d}_{g}"]
                m = (df["lang"] == g).to_numpy()
                z = (df.loc[m, f"{d}_{p['teacher']}"].to_numpy() - p["mu"]) / p["sd"]
                v[m] = p["t0_mu"] + p["t0_sd"] * np.nan_to_num(z, nan=0.0)
            res[d] = v
        out[split] = {"T56": pd.DataFrame(res)}
        st = structural_scores(df)
        for k, x in st.items():
            out[split][k] = pd.DataFrame({"id": df["id"].to_numpy(), "V": x, "A": x})
        print(f"[{split}] part procédure : " + ", ".join(
            f"{s} {(-st['S_proc'][(df['source'] == s).to_numpy()]).mean():.3f}" for s in sorted(df.source.unique())))
    register("T56", 2, "Lexiques humains non NRC par phrases : Warriner (EN) / FAN + Bonin (FR), standardisés par "
                       "langue (train), échelle de T0 ; sans mot reconnu → moyenne", RES, time.time() - t0,
             out["train"]["T56"], out["test"]["T56"])
    register("S_fr", 1, "Indicatrice texte français (assemblee, senat) — candidat structurel", "aucune", 0,
             out["train"]["S_fr"], out["test"]["S_fr"])
    register("S_proc", 1, "−1 si formule de procédure (motifs a priori, src/structural.py), 0 sinon", "aucune", 0,
             out["train"]["S_proc"], out["test"]["S_proc"])
    print(f"durée {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
