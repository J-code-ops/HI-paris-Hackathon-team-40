"""Test unitaire du calage CCC sur des cibles synthétiques (aucune vraie note).

Usage : hackathon-hi/bin/python scripts/test_calibrate.py

Pour plusieurs cibles fabriquées y = a + b·(T0 − T̄0) + c·(C_clean − moy) + bruit, bornées à [0,1], on calcule
le CCC exact des **vrais fichiers** sub01, sub02, sub03 (bornage compris), on l'arrondit à 2 décimales comme le
leaderboard, puis on résout (src/calibration.solve_exact). Exigence de la consigne : ȳ et τ retrouvés à ± 0,005.
Puis on simule sub04 = T0 calé avec ces estimations, on note son CCC (arrondi) et on résout à 4 équations.
Critères rapportés : (1) |erreur| ≤ 0,005 sur ȳ et τ (3 puis 4 soumissions) ; (2) CCC(sub04) à ≤ 0,01 de ρ_T0
(ce qui compte pour le score : le CCC tolère une erreur d'échelle). Constat (journal, 28/11) : (1) n'est pas tenu
dans tous les scénarios à 2 décimales — limite d'information (intervalle Monte-Carlo) et non-linéarité (cible
tronquée à [0,1], bornage de sub02) ; (2) est tenu partout.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import SubStats, calibrated, closed_form, monte_carlo, solve_exact  # noqa: E402
from src.candidates import load_candidate  # noqa: E402
from src.config import SUBMISSIONS, TARGETS  # noqa: E402
from src.metrics import ccc  # noqa: E402

FILES = ["sub01_T0_raw", "sub02_T0_stretch2.5", "sub03_T0_plus0.10"]
# (a, b, c, bruit) : de la cible très liée à T0 à la cible presque indépendante de T0
SCENARIOS = [(0.55, 1.0, 0.0, 0.05), (0.50, 0.6, 0.8, 0.08), (0.45, 0.3, 1.0, 0.10), (0.60, 2.0, 0.0, 0.12),
             (0.40, 0.5, 0.5, 0.15)]


def main() -> None:
    T0, Cc = load_candidate("T0", "test"), load_candidate("C_clean", "test")
    subs = [pd.read_csv(SUBMISSIONS / f"{f}.csv") for f in FILES]
    rng = np.random.default_rng(0)
    worst = {"ybar": 0.0, "tau": 0.0, "ybar4": 0.0, "tau4": 0.0, "ccc_gap": 0.0}
    for d, t in zip("VA", TARGETS):
        t0 = T0[d].to_numpy(np.float64)
        u = t0 - t0.mean()
        cc = Cc[d].to_numpy(np.float64)
        nu = float(u.var())
        stats = [SubStats.of(s[t].to_numpy(), u) for s in subs]
        for a, b, c, e in SCENARIOS:
            y = np.clip(a + b * u + c * (cc - cc.mean()) + rng.normal(0, e, len(u)), 0, 1)
            C = [round(ccc(y, s[t].to_numpy()), 2) for s in subs]
            ex = solve_exact(C, stats, nu)
            cf = closed_form(*C, m=float(t0.mean()), nu=nu)
            mc = monte_carlo(C, stats, nu, 2, n=4000)
            ey, et = abs(ex.ybar - y.mean()), abs(ex.tau - y.std())
            worst["ybar"], worst["tau"] = max(worst["ybar"], ey), max(worst["tau"], et)
            p4 = np.clip(calibrated(t0, ex.ybar, ex.tau), 0, 1)          # sub04 simulée (format : bornée)
            c4 = ccc(y, p4)
            ex4 = solve_exact(C + [round(c4, 2)], stats + [SubStats.of(p4, u)], nu)
            rho = np.corrcoef(y, u)[0, 1]
            worst["ybar4"] = max(worst["ybar4"], abs(ex4.ybar - y.mean()))
            worst["tau4"] = max(worst["tau4"], abs(ex4.tau - y.std()))
            worst["ccc_gap"] = max(worst["ccc_gap"], rho - c4)
            print(f"{d} a={a} b={b} c={c} bruit={e} | CCC arrondis {C} | vrai ȳ {y.mean():.4f} τ {y.std():.4f} "
                  f"ρ {np.corrcoef(y, u)[0, 1]:.3f} | exact ȳ {ex.ybar:.4f} τ {ex.tau:.4f} ρ {ex.rho:.3f} "
                  f"(écarts {ey:.4f} / {et:.4f}) | fermé ȳ {cf.ybar:.4f} τ {cf.tau:.4f} | MC ȳ "
                  f"[{mc.get('ybar', [np.nan] * 3)[0]:.4f}, {mc.get('ybar', [np.nan] * 3)[2]:.4f}] | 4 subs : écarts "
                  f"{abs(ex4.ybar - y.mean()):.4f} / {abs(ex4.tau - y.std()):.4f} | CCC(sub04) {c4:.4f} vs ρ {rho:.4f}")
    ok1 = worst["ybar"] <= 0.005 and worst["tau"] <= 0.005
    ok2 = worst["ccc_gap"] <= 0.01
    print(f"\n(1) écart max à 3 soumissions : ȳ {worst['ybar']:.4f}, τ {worst['tau']:.4f} ; à 4 : ȳ {worst['ybar4']:.4f}, "
          f"τ {worst['tau4']:.4f} → {'OK' if ok1 else 'NON TENU (> 0,005)'}")
    print(f"(2) perte max de CCC de T0 calé par rapport à ρ_T0 : {worst['ccc_gap']:.4f} → {'OK (≤ 0,01)' if ok2 else 'ÉCHEC'}")
    sys.exit(0 if (ok1 and ok2) else 1)


if __name__ == "__main__":
    main()
