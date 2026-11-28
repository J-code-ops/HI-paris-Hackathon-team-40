"""Mélange final w* = Σ⁻¹κ, par cible, à partir des scores leaderboard des candidats soumis avec m = ȳ, λ = 1.

Usage :
  hackathon-hi/bin/python scripts/blend.py --target V --scored C_clean:0.412 tfidf_Cclean:0.398 T0:0.301 \
      [--name sub09_blend] [--other-target-from sub08_x]

- ȳ et τ² sont relus dans work/artifacts/calibration.json (scripts/calibrate.py) ; pour chaque candidat k
  « NOM:R », κ_k = cov(y, u_k) = (R·τ² + var(u_k))/2 (Calibrator.candidate_cov, ū_k = ȳ car soumis avec m = ȳ).
- Σ = covariance des candidats sur le test (aucune cible nécessaire) ; w* = Σ⁻¹κ ; R² attendu = κᵀw*/τ².
- Écrit la soumission (colonne de la cible ; l'autre colonne est recopiée de --other-target-from) avec vérification
  du format. Rien n'est envoyé.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import Calibrator, TargetMoments, blend_weights  # noqa: E402
from src.candidates import load_candidate  # noqa: E402
from src.config import ARTIFACTS, SUBMISSIONS, TARGETS  # noqa: E402
from src.submission import write_submission  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["V", "A"], required=True)
    ap.add_argument("--scored", nargs="+", required=True, help="NOM:R (score leaderboard, soumis avec m = ȳ, λ = 1)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--other-target-from", default=None, help="soumission dont on recopie l'autre colonne")
    args = ap.parse_args()
    d = args.target
    cal = json.loads((ARTIFACTS / "calibration.json").read_text())[d]
    tm = TargetMoments(cal["ybar"], cal["tau2"], cal["kappa"], cal.get("method", "?"))
    names, R = zip(*[(s.split(":")[0], float(s.split(":")[1])) for s in args.scored])
    U = np.column_stack([load_candidate(n, "test")[d].to_numpy(np.float64) for n in names])
    kappa = np.array([Calibrator.candidate_cov(r, U[:, j].var(), tm.ybar, tm)["cov_y_u"] for j, r in enumerate(R)])
    res = blend_weights(U, kappa, tm.tau2)
    for n, r, k, w in zip(names, R, kappa, res["weights"]):
        print(f"  {n:16s} R {r:.4f}  κ {k:.6f}  w* {w:+.3f}")
    print(f"conditionnement de Σ {res['cond_sigma']:.1f} ; R² attendu {res.get('r2_expected', float('nan')):.4f}")
    if args.name:
        p = tm.ybar + (U - U.mean(0)) @ np.asarray(res["weights"])
        ids = load_candidate(names[0], "test")["id"].to_numpy()
        other = 1 - "VA".index(d)
        if args.other_target_from:
            o = pd.read_csv(SUBMISSIONS / f"{args.other_target_from}.csv").set_index("id").loc[ids, TARGETS[other]]
            o = o.to_numpy()
        else:
            o = np.full(len(ids), 0.5)
        cols = {TARGETS["VA".index(d)]: p, TARGETS[other]: o}
        path = SUBMISSIONS / f"{args.name}.csv"
        write_submission(ids, cols[TARGETS[0]], cols[TARGETS[1]], path)
        (SUBMISSIONS / f"{args.name}.json").write_text(json.dumps(
            {"target": d, "candidates": names, "scores": R, "kappa": kappa.tolist(), **res,
             "other_target_from": args.other_target_from}, indent=1))
        print(f"→ {path}")


if __name__ == "__main__":
    main()
