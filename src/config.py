"""Chemins et constantes partagés par tout le projet.

Pourquoi un module dédié : tous les scripts (conversion, professeurs, benchmark, predict.py) doivent
pointer vers les mêmes fichiers. Centraliser les chemins évite qu'un script lise une version périmée
d'un artefact appris (scaler, ACP…), ce qui casserait la règle « ajusté une fois, puis seulement appliqué ».
"""
from __future__ import annotations

import os
from pathlib import Path

def _find_root() -> Path:
    """Racine du projet : variable HICK_ROOT si définie ; sinon dossier parent de src/ ; dans un notebook
    (pas de __file__), premier dossier parent du répertoire courant qui contient work/ et y_test_zero.csv."""
    if os.environ.get("HICK_ROOT"):
        return Path(os.environ["HICK_ROOT"]).resolve()
    try:
        return Path(__file__).resolve().parents[1]
    except NameError:
        here = Path.cwd().resolve()
        for d in (here, *here.parents):
            if (d / "work").is_dir() and (d / "y_test_zero.csv").exists():
                return d
        return here


ROOT = _find_root()
WORK = ROOT / "work"
LOGS = WORK / "logs"
SUBMISSIONS = WORK / "submissions"
ARTIFACTS = WORK / "artifacts"      # objets appris (paramètres d'ACP, etc.)
TEACHERS = WORK / "teachers"        # pseudo-notes des professeurs

# Règle du 28/11 : aucun modèle pré-entraîné → plus de cache Hugging Face (supprimé de work/).

# Données brutes (jamais modifiées).
RAW_TRAIN = ROOT / "x_train_final.csv"
RAW_TEST = ROOT / "x_test_final.csv"
TEMPLATE = ROOT / "y_test_zero.csv"   # gabarit officiel de soumission (zéros normaux)

# Données converties.
PQ_TRAIN = WORK / "train.parquet"
PQ_TEST = WORK / "test.parquet"

# Colonnes non numériques ; tout le reste est une variable float32.
ID_COL, TEXT_COL, DATE_COL, SOURCE_COL = "id", "clean_text", "date", "source"
META_COLS = [ID_COL, TEXT_COL, DATE_COL, SOURCE_COL]
TARGETS = ["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]
SOURCES = ["assemblee", "senat", "uk_commons", "us_congress"]

# Faits attendus (CLAUDE.md) : servent aux contrôles de cohérence.
EXPECTED = {
    "train": {"n": 869_896, "id_min": 0, "id_max": 869_895},
    "test": {"n": 372_812, "id_min": 869_896, "id_max": 1_242_707, "per_source": 93_203},
}

SEED = 20261128

for _d in (WORK, LOGS, SUBMISSIONS, ARTIFACTS, TEACHERS):
    _d.mkdir(parents=True, exist_ok=True)
