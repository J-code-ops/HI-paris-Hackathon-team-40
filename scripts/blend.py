"""Mélange final pour le CCC (A7) : w* = Σ⁻¹κ, puis ré-étirement à la moyenne ȳ et à l'écart-type τ de la cible.

Usage :
  hackathon-hi/bin/python scripts/blend.py [--V T0 tfidf_Cclean S_fr T56] [--A ...] --name sub09_blend [--mc 5000]

- κ_j : work/artifacts/kappas.json (scripts/measure_candidates.py ; T0 vient du calage) ; ȳ, τ :
  work/artifacts/calibration.json. Par défaut : tous les candidats mesurés.
- Σ = covariances des candidats centrés **sur le test** (aucune cible) ; Σ + εI si mal conditionnée.
- p = ȳ + τ·(Σ_j w_j u_j)/√(w*ᵀΣw*) ; CCC attendu = √(κᵀΣ⁻¹κ)/τ.
- Monte-Carlo sur l'arrondi des scores (calage + candidats, ± 0,5·10^−digits) : intervalle à 95 % du CCC attendu
  et des poids.
- Bornage [0,1] (obligatoire pour le format) : son effet sur le CCC est simulé avec une cible gaussienne
  compatible avec les paramètres calés (y = ȳ + Uβ + e, β = Σ⁻¹κ, Var e = τ² − κᵀΣ⁻¹κ) et rapporté.
Rien n'est envoyé ; le fichier est vérifié (format) et une fiche JSON est écrite.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import (Moments, SubStats, blend_predict, blend_weights, measure_candidate,  # noqa: E402
                             solve_exact)
from src.candidates import load_candidate  # noqa: E402
from src.config import ARTIFACTS, SUBMISSIONS, TARGETS  # noqa: E402
from src.metrics import ccc  # noqa: E402
from src.submission import write_submission  # noqa: E402


def mc_blend(d: str, names: list[str], U: np.ndarray, cal: dict, kap: dict, n: int, seed: int = 0) -> dict:
    """Intervalle du CCC attendu et des poids en tirant l'arrondi de tous les scores utilisés."""
    rng = np.random.default_rng(seed)
    h = 0.5 * 10.0 ** -cal["digits"]
    files = cal[d]["files"]
    C0 = [float(cv if d == "V" else ca) for _, cv, ca in cal["inputs"]]
    st0 = [SubStats(**files[f]) for f, _, _ in cal["inputs"]]
    nu = cal[d]["nu"]
    res = []
    for _ in range(n):
        m = solve_exact([c + rng.uniform(-h, h) for c in C0], st0, nu)
        if m.tau2 <= 0:
            continue
        k = []
        for j, nm in enumerate(names):
            r = kap[d][nm]
            if nm == "T0":
                k.append(m.kappa)
            else:
                st = SubStats(r["file_mean"], r["file_var"], r["beta"])
                k.append(measure_candidate(r["C"] + rng.uniform(-h, h), st, m)["kappa"])
        b = blend_weights(U, np.array(k), m.tau)
        res.append([b["ccc_expected"]] + list(np.array(b["weights"]) / np.abs(b["weights"]).sum()))
    a = np.array(res)
    return {"ccc_expected": np.nanpercentile(a[:, 0], [2.5, 50, 97.5]).tolist(),
            "weights_normalized": {nm: np.nanpercentile(a[:, j + 1], [2.5, 50, 97.5]).tolist()
                                   for j, nm in enumerate(names)}, "n_valid": len(a)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--V", nargs="+", default=None)
    ap.add_argument("--A", nargs="+", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--mc", type=int, default=5000)
    ap.add_argument("--save-final", default=None, metavar="DOSSIER_ELEVE",
                    help="écrit DOSSIER_ELEVE/final_calibration.json (constantes appliquées par predict.py)")
    ap.add_argument("--student", default="tfidf_Cclean", help="élève de repli (mode texte seul / composantes absentes)")
    args = ap.parse_args()
    cal = json.loads((ARTIFACTS / "calibration.json").read_text())
    kap = json.loads((ARTIFACTS / "kappas.json").read_text())
    cols, meta, ids = {}, {"name": args.name, "columns": {}}, None
    for d in "VA":
        names = getattr(args, d) or list(kap[d])
        e = cal[d]["exact"]
        m = Moments(e["ybar"], e["tau2"], e["kappa"], e["nu"], e["method"])
        frames = [load_candidate(n, "test") for n in names]
        ids = frames[0]["id"].to_numpy()
        U = np.column_stack([f[d].to_numpy(np.float64) for f in frames])
        k = np.array([kap[d][n]["kappa"] for n in names])
        b = blend_weights(U, k, m.tau)
        p = blend_predict(U, b["weights"], m.ybar, m.tau)
        # effet du bornage, simulé avec une cible gaussienne compatible avec (ȳ, τ, κ)
        rng = np.random.default_rng(1)
        Uc = U - U.mean(0)
        S = Uc.T @ Uc / len(Uc)
        beta = np.linalg.solve(S + b["eps"] * np.eye(len(S)), k)
        resid = max(m.tau2 - float(k @ beta), 1e-12)
        y_sim = m.ybar + Uc @ beta + rng.normal(0, np.sqrt(resid), len(Uc))
        sim = {"ccc_sim_unclipped": ccc(y_sim, p), "ccc_sim_clipped": ccc(y_sim, np.clip(p, 0, 1)),
               "clipped_fraction": float(((p < 0) | (p > 1)).mean())}
        mc = mc_blend(d, names, U, cal, kap, args.mc)
        cols[d] = p
        Uc_ = U - U.mean(0)
        st_u = load_candidate(args.student, "test")[d].to_numpy(np.float64)
        sgn = float(np.sign(kap[d].get(args.student, {}).get("kappa", 1.0)) or 1.0)
        final = {"ybar": m.ybar, "tau": m.tau, "names": names, "weights": list(b["weights"]),
                 "means": U.mean(0).tolist(), "sd_comb": float((Uc_ @ np.asarray(b["weights"])).std()),
                 "fallback": {"student": args.student, "mean": float(st_u.mean()), "sd": float(st_u.std()), "sign": sgn}}
        meta.setdefault("final", {})[d] = final
        meta["columns"][d] = {"candidates": names, "kappa": k.tolist(), **b, **sim, "monte_carlo": mc,
                              "ybar": m.ybar, "tau": m.tau}
        print(f"\n=== {d} === candidats {names}")
        for n, kk, w in zip(names, k, b["weights"]):
            print(f"  {n:14s} κ {kk:+.6g}  ρ {kap[d][n]['rho']:+.4f}  w* {w:+.4f}")
        print(f"  CCC attendu {b['ccc_expected']:.4f} (IC 95 % arrondi [{mc['ccc_expected'][0]:.4f}, "
              f"{mc['ccc_expected'][2]:.4f}]) ; meilleur seul {max(kap[d][n]['rho'] for n in names):.4f} ; "
              f"cond(Σ) {b['cond_sigma']:.1f}, ε {b['eps']:.2g}")
        print(f"  bornage : {sim['clipped_fraction']:.3%} des valeurs ; CCC simulé {sim['ccc_sim_unclipped']:.4f} → "
              f"{sim['ccc_sim_clipped']:.4f} après bornage (obligatoire pour le format)")
    if args.save_final:
        Path(args.save_final).mkdir(parents=True, exist_ok=True)
        (Path(args.save_final) / "final_calibration.json").write_text(json.dumps(meta["final"], indent=1))
        print(f"→ constantes du calage final : {Path(args.save_final) / 'final_calibration.json'}")
    if args.name:
        path = SUBMISSIONS / f"{args.name}.csv"
        write_submission(ids, cols["V"], cols["A"], path)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=float))
        print(f"→ {path}")


if __name__ == "__main__":
    main()
