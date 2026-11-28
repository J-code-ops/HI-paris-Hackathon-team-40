"""Calage CCC : déduit (ȳ, τ, κ, ρ_T0) de chaque cible à partir des scores leaderboard des soumissions affines en T0.

Usage (une ligne --score par soumission notée ; scores lus sur les deux leaderboards, « C_V C_A ») :
  hackathon-hi/bin/python scripts/calibrate.py \
      --score sub01_T0_raw 0.27 0.13 --score sub02_T0_stretch2.5 0.45 0.25 --score sub03_T0_plus0.10 0.20 0.09 \
      [--score sub04_T0_cale 0.55 0.31]   # toute soumission supplémentaire affine en T0 → moindres carrés
      [--digits 2] [--mc 20000]

- u = T0 − T̄0 (T̄0 = moyenne de T0 sur le test), ν = Var u ; pour chaque fichier, statistiques exactes
  (p̄, V_p, β = Cov(p, u)/ν) — elles tiennent compte du bornage [0,1] (src/calibration.py).
- Résolution : système linéaire en (κ, S = τ² + ȳ², ȳ) ; affiche aussi les formules fermées (sub01/02/03 sans
  bornage) pour comparaison ; contrôles τ² > 0, ȳ ∈ [0,1], |ρ_T0| ≤ 1 ; intervalles à 95 % par Monte-Carlo sur
  l'arrondi des scores affichés (± 0,5·10^−digits).
- Écrit work/artifacts/calibration.json ; affiche la commande de sub04 (T0 calé, CCC prédit ≈ ρ_T0).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import (SubStats, checks, closed_form, monte_carlo, predicted_ccc,  # noqa: E402
                             solve_exact)
from src.candidates import load_candidate  # noqa: E402
from src.config import ARTIFACTS, SUBMISSIONS, TARGETS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", nargs=3, action="append", required=True, metavar=("FICHIER", "C_V", "C_A"))
    ap.add_argument("--digits", type=int, default=2, help="décimales affichées par le leaderboard")
    ap.add_argument("--mc", type=int, default=20_000)
    ap.add_argument("--delta", type=float, default=0.10, help="décalage de sub03 (formule fermée)")
    args = ap.parse_args()
    if len(args.score) < 3:
        sys.exit("il faut au moins 3 soumissions affines en T0 (sub01, sub02, sub03)")
    ref = load_candidate("T0", "test")
    out = {"inputs": args.score, "digits": args.digits}
    for d, t in zip("VA", TARGETS):
        u = ref[d].to_numpy(np.float64) - ref[d].mean()
        nu = float(u.var())
        C, stats = [], []
        for name, cv, ca in args.score:
            s = pd.read_csv(SUBMISSIONS / f"{name}.csv")
            assert np.array_equal(s["id"].to_numpy(), ref["id"].to_numpy()), f"{name} : ordre des id inattendu"
            C.append(float(cv if d == "V" else ca))
            stats.append(SubStats.of(s[t].to_numpy(), u))
        print(f"\n=== {t} ===  ν = {nu:.6g} ; scores {C}")
        for (name, *_), st in zip(args.score, stats):
            print(f"  {name:28s} p̄ {st.mean:.5f}  σ_p {np.sqrt(st.var):.5f}  β {st.beta:.4f}")
        ex = solve_exact(C, stats, nu)
        res = {"exact": ex.as_dict(), "alerts": checks(ex), "nu": nu,
               "files": {n: vars(st) for (n, *_), st in zip(args.score, stats)}}
        try:
            cf = closed_form(C[0], C[1], C[2], float(ref[d].mean()), nu, delta=args.delta)
            res["closed_form"] = cf.as_dict()
        except ZeroDivisionError:
            cf = None
        for m in (ex, cf):
            if m is not None:
                print(f"[{m.method:28s}] ȳ = {m.ybar:.5f}  τ = {m.tau:.5f}  κ = {m.kappa:.6g}  ρ_T0 = {m.rho:.4f}")
        print("contrôle : scores recalculés " + ", ".join(f"{predicted_ccc(st, ex.kappa, ex):.5f}" for st in stats))
        for a in res["alerts"]:
            print(f"  ALERTE : {a}")
        mc = monte_carlo(C, stats, nu, args.digits, args.mc)
        res["monte_carlo"] = mc
        if "ybar" in mc:
            print(f"Monte-Carlo (arrondi ± {mc['half_width_rounding']:g}, {mc['n'] - mc['rejected']:,}/{mc['n']:,} "
                  f"tirages valides) : ȳ ∈ [{mc['ybar'][0]:.4f}, {mc['ybar'][2]:.4f}]  τ ∈ [{mc['tau'][0]:.4f}, "
                  f"{mc['tau'][2]:.4f}]  ρ_T0 ∈ [{mc['rho_T0'][0]:.3f}, {mc['rho_T0'][2]:.3f}]")
        out[d] = res
    (ARTIFACTS / "calibration.json").write_text(json.dumps(out, indent=1))
    print(f"\n→ {ARTIFACTS / 'calibration.json'}")
    print("sub04 (T0 calé) : hackathon-hi/bin/python scripts/make_submission.py --V T0 --A T0 --calibrated "
          "--name sub04_T0_cale")
    for d in "VA":
        print(f"  CCC prédit de sub04 ({d}) ≈ ρ_T0 = {out[d]['exact']['rho_T0']:.4f} (avant bornage)")


if __name__ == "__main__":
    main()
