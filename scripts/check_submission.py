"""Vérifie qu'un ou plusieurs fichiers de soumission respectent exactement le format de y_test_zero.csv.

Usage : hackathon-hi/bin/python scripts/check_submission.py work/submissions/*.csv
Code de sortie 1 si au moins un fichier est invalide (utilisable avant chaque envoi).
Contrôles : en-tête identique, 372 812 lignes, mêmes id dans le même ordre, aucune valeur manquante,
valeurs numériques dans [0,1], prédiction non constante.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.submission import describe, validate  # noqa: E402


def main(paths: list[str]) -> int:
    bad = 0
    for p in map(Path, paths):
        problems = validate(p)
        status = "OK" if not problems else "INVALIDE"
        print(f"[{status}] {p.name} — {describe(p) if not problems else '; '.join(problems)}")
        bad += bool(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
