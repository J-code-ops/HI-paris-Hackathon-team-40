"""Mesure κ_j et ρ_j des candidats soumis calés (A6), à partir de leurs scores leaderboard.

Usage :
  hackathon-hi/bin/python scripts/measure_candidates.py --score sub05_cale 0.31 0.18 --score sub06_cale 0.12 0.05 ...

- Chaque fichier work/submissions/<FICHIER>.csv a une fiche JSON (make_submission.py --calibrated) qui dit quel
  candidat est dans chaque colonne ; ȳ, τ viennent de work/artifacts/calibration.json.
- κ_j = C_j·(τ² + V_p + (ȳ − p̄)²)/(2β_j), statistiques exactes du fichier (bornage compris), β_j = Cov(p, u_j)/ν_j ;
  sans bornage : κ_j = C_j(τ² + λ²ν_j)/(2λ). ρ_j = κ_j/(τ√ν_j) = CCC atteignable par ce candidat seul.
- T0 est ajouté d'office (κ_T0 du calage). Écrit work/artifacts/kappas.json (lu par blend.py et make_submission.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import Moments, SubStats, measure_candidate  # noqa: E402
from src.candidates import load_candidate  # noqa: E402
from src.config import ARTIFACTS, SUBMISSIONS, TARGETS  # noqa: E402


def moments(cal: dict, d: str) -> Moments:
    e = cal[d]["exact"]
    return Moments(e["ybar"], e["tau2"], e["kappa"], e["nu"], e["method"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", nargs=3, action="append", default=[], metavar=("FICHIER", "C_V", "C_A"))
    args = ap.parse_args()
    cal = json.loads((ARTIFACTS / "calibration.json").read_text())
    path = ARTIFACTS / "kappas.json"
    out = json.loads(path.read_text()) if path.exists() else {"V": {}, "A": {}}
    for d in "VA":
        m = moments(cal, d)
        out[d]["T0"] = {"kappa": m.kappa, "rho": m.rho, "source": "calage"}
    for name, cv, ca in args.score:
        meta = json.loads((SUBMISSIONS / f"{name}.json").read_text())
        sub = pd.read_csv(SUBMISSIONS / f"{name}.csv")
        for d, t, c in (("V", TARGETS[0], float(cv)), ("A", TARGETS[1], float(ca))):
            cand = meta["columns"][d]["candidate"]
            u = load_candidate(cand, "test")[d].to_numpy(np.float64)
            st = SubStats.of(sub[t].to_numpy(), u)
            mm = moments(cal, d)
            r = measure_candidate(c, st, mm)
            r.update(rho=r["kappa"] / (mm.tau * float(np.std(u))), file=name, nu=float(np.var(u)))
            out[d][cand] = r
            print(f"{d} {cand:14s} C {c:.4f} → κ {r['kappa']:.6g}  ρ {r['rho']:+.4f}  ({name})")
    path.write_text(json.dumps(out, indent=1))
    print(f"→ {path}")


if __name__ == "__main__":
    main()
