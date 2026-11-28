"""Calage final appliqué au contrôle du code : p = ȳ + τ·(Σ_j w_j (u_j − ū_j)) / σ_comb, par cible.

Les constantes (ȳ, τ, poids w_j, moyennes ū_j et écart-type σ_comb de la combinaison) sont estimées **une fois**
(scripts/blend.py --save-final : ū_j et σ_comb sur le test complet, ȳ et τ par le leaderboard) et sauvegardées
dans <dossier de l'élève>/final_calibration.json. Au contrôle on ne recalcule rien sur le fichier de 10 000 lignes
(sa moyenne n'est pas celle du test) : on applique.
Composantes calculables à l'inférence : l'élève (tfidf_Cclean, cnn_Cclean), T0 (colonnes nrc_*_mean fournies),
T4 (colonnes B/H + ACP sauvegardée), S_fr et S_proc (code), T56 (lexiques de work/external/, présents sur notre
VM mais jamais livrés). Si une composante manque (variables absentes, lexiques absents, autre corpus), **repli**
sur l'élève seul calé : p = ȳ + sign·τ·(u_élève − ū_élève)/σ_élève — signalé.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FINAL_FILE = "final_calibration.json"
T0_COLS = {"V": "nrc_V_mean", "A": "nrc_A_mean"}


def component(name: str, d: str, df: pd.DataFrame, student_pred: pd.DataFrame, student_kind: str):
    """Valeurs du candidat `name` pour la cible d, ou None s'il n'est pas calculable sur ce fichier."""
    if name in ("tfidf_Cclean", "cnn_Cclean"):
        want = "tfidf" if name.startswith("tfidf") else "charcnn"
        return student_pred[d].to_numpy(np.float64) if student_kind == want else None
    if name == "T0":
        c = T0_COLS[d]
        return df[c].to_numpy(np.float64) if c in df.columns and df[c].notna().all() else None
    if name in ("S_fr", "S_proc"):
        from .structural import structural_scores

        if name == "S_fr" and (df["source"] == "inconnue").all():
            return None
        return structural_scores(df)[name]
    if name == "T4":
        from .teachers import T4_SPEC, T4Teacher

        if not set(T4_SPEC[d]).issubset(df.columns):
            return None
        return T4Teacher().score(df)[d].to_numpy(np.float64)
    if name == "T56":
        from .config import ARTIFACTS, WORK
        from .teachers import T5Teacher, T6Teacher, language

        if not (WORK / "external" / "warriner").exists() or not (ARTIFACTS / "t56.json").exists():
            return None
        par = json.loads((ARTIFACTS / "t56.json").read_text())
        lang = language(df["source"])
        v = np.empty(len(df))
        for g, T in (("en", T5Teacher), ("fr", T6Teacher)):
            p = par[f"{d}_{g}"]
            m = lang == g
            z = (T(workers=1).score(df[m])[d].to_numpy(np.float64) - p["mu"]) / p["sd"]
            v[m] = p["t0_mu"] + p["t0_sd"] * np.nan_to_num(z, nan=0.0)
        return v
    return None


def apply_final(df: pd.DataFrame, student_pred: pd.DataFrame, student_kind: str, model_dir: Path,
                log=print) -> tuple[pd.DataFrame, dict]:
    """Applique final_calibration.json s'il existe ; sinon renvoie la prédiction de l'élève inchangée."""
    path = Path(model_dir) / FINAL_FILE
    if not path.exists():
        return student_pred, {"final_calibration": None}
    cfg = json.loads(path.read_text())
    out = student_pred.copy()
    info = {"final_calibration": {}}
    for d in ("V", "A"):
        c = cfg[d]
        comps = {n: component(n, d, df, student_pred, student_kind) for n in c["names"]}
        missing = [n for n, v in comps.items() if v is None]
        if not missing:
            z = sum(w * (comps[n] - mu) for n, w, mu in zip(c["names"], c["weights"], c["means"]))
            out[d] = c["ybar"] + c["tau"] * z / c["sd_comb"]
            info["final_calibration"][d] = {"mode": "mélange", "names": c["names"]}
        else:
            f = c["fallback"]
            out[d] = c["ybar"] + f["sign"] * c["tau"] * (student_pred[d].to_numpy(np.float64) - f["mean"]) / f["sd"]
            info["final_calibration"][d] = {"mode": "repli élève seul", "missing": missing}
            log(f"[calage] {d} : composante(s) absente(s) {missing} → repli sur l'élève seul calé")
    return out, info
