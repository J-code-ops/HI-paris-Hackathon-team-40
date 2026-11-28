"""Fabrique une soumission à partir de deux candidats (un par cible), avec réglage affine p = m + λ·(u − ū).

Usage :
  hackathon-hi/bin/python scripts/make_submission.py --V C_clean --A C_eq_clean --name sub04_x \
      [--m_V 0.55] [--lambda_V 1] [--delta_V 0] [--m_A ...] [--lambda_A ...] [--delta_A ...]

- u = note du candidat sur le test (work/candidates/<cand>__test.parquet), ū = sa moyenne sur le test ;
- m par défaut = ū (candidat inchangé) ; λ par défaut = 1 ; delta est ajouté à m (ex. sub03 = T0 + 0,05) ;
- bornage dans [0,1], réalignement sur les id de y_test_zero.csv, vérification complète du format
  (src/submission.validate) : le script échoue si le fichier n'est pas conforme ;
- **mode calé** (`--calibrated`, métrique CCC) : p = ȳ + sign(κ_j)·(τ/√ν_j)·u_j pour chaque colonne, avec ȳ, τ
  relus dans work/artifacts/calibration.json (scripts/calibrate.py) ; sign(κ_j) relu dans
  work/artifacts/kappas.json si le candidat a déjà été mesuré, sinon + (candidats orientés dans le sens de la
  cible) ; `--ybar_V/--tau_V…` permettent de forcer des valeurs (tests). Les autres options m/λ/δ sont alors ignorées ;
- une fiche JSON est écrite à côté (paramètres, candidats, moyenne/variance/pente sur T0 de chaque colonne,
  part bornée) : c'est ce que lit scripts/calibrate.py.
Aucune soumission n'est envoyée : le fichier est seulement écrit dans work/submissions/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.calibration import SubStats, affine, calibrated  # noqa: E402
from src.candidates import load_candidate  # noqa: E402
from src.config import ARTIFACTS, SUBMISSIONS, TARGETS  # noqa: E402
from src.submission import describe, write_submission  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--V", required=True, help="candidat pour la valence")
    ap.add_argument("--A", required=True, help="candidat pour l'arousal")
    ap.add_argument("--name", required=True, help="nom du fichier (sans .csv)")
    for d in "VA":
        ap.add_argument(f"--m_{d}", type=float, default=None)
        ap.add_argument(f"--lambda_{d}", type=float, default=1.0)
        ap.add_argument(f"--delta_{d}", type=float, default=0.0)
        ap.add_argument(f"--ybar_{d}", type=float, default=None, help="mode calé : ȳ forcé")
        ap.add_argument(f"--tau_{d}", type=float, default=None, help="mode calé : τ forcé")
    ap.add_argument("--calibrated", action="store_true", help="p = ȳ + sign(κ)·τ·u/σ_u (optimum du CCC)")
    args = ap.parse_args()
    cal = json.loads((ARTIFACTS / "calibration.json").read_text()) if args.calibrated and \
        (ARTIFACTS / "calibration.json").exists() else {}
    kap = json.loads((ARTIFACTS / "kappas.json").read_text()) if (ARTIFACTS / "kappas.json").exists() else {}

    ref = load_candidate("T0", "test")          # référence pour la pente β (utilisée par calibrate.py)
    cols, meta = {}, {"name": args.name, "columns": {}}
    ids = None
    for d in "VA":
        cand = getattr(args, d)
        c = load_candidate(cand, "test")
        if ids is None:
            ids = c["id"].to_numpy()
        assert np.array_equal(c["id"].to_numpy(), ids) and np.array_equal(ref["id"].to_numpy(), ids)
        u = c[d].to_numpy(np.float64)
        if args.calibrated:
            ybar = getattr(args, f"ybar_{d}") if getattr(args, f"ybar_{d}") is not None else cal[d]["exact"]["ybar"]
            tau = getattr(args, f"tau_{d}") if getattr(args, f"tau_{d}") is not None else cal[d]["exact"]["tau"]
            sign = float(np.sign(kap.get(d, {}).get(cand, {}).get("kappa", 1.0)) or 1.0)
            cols[d] = calibrated(u, ybar, tau, sign)
            m, lam = ybar, sign * tau / u.std()
            meta["columns"][d] = {"candidate": cand, "mode": "calé", "ybar": ybar, "tau": tau, "sign": sign,
                                  "m": m, "lambda": lam, "u_mean": float(u.mean()), "u_var": float(u.var())}
        else:
            m = (u.mean() if getattr(args, f"m_{d}") is None else getattr(args, f"m_{d}")) + getattr(args, f"delta_{d}")
            lam = getattr(args, f"lambda_{d}")
            cols[d] = affine(u, m, lam)
            meta["columns"][d] = {"candidate": cand, "m": m, "lambda": lam, "u_mean": float(u.mean()),
                                  "u_var": float(u.var())}
    path = SUBMISSIONS / f"{args.name}.csv"
    out = write_submission(ids, cols["V"], cols["A"], path)
    for d, t in zip("VA", TARGETS):
        p = out[t].to_numpy(np.float64)
        meta["columns"][d]["submitted"] = SubStats.of(p, ref[d].to_numpy()).__dict__          # β relatif à T0
        u_own = load_candidate(meta["columns"][d]["candidate"], "test")[d].to_numpy()
        meta["columns"][d]["submitted_vs_own"] = SubStats.of(p, u_own).__dict__              # β relatif à u_j
        meta["columns"][d]["clipped_fraction"] = float(((p == 0) | (p == 1)).mean())
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"[OK] {path.name} — {describe(path)}")
    print(json.dumps(meta["columns"], indent=1))


if __name__ == "__main__":
    main()
