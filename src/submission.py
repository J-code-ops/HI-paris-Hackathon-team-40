"""Écriture et vérification des fichiers de soumission.

Le format de référence est le gabarit officiel y_test_zero.csv : en-tête
`id,valence_chunks_weighted_mean,arousal_chunks_weighted_mean`, 372 812 lignes, id 869 896 → 1 242 707 dans
cet ordre. Ses zéros sont normaux : on n'en lit que l'en-tête et les id.

On réaligne toujours les prédictions sur les id du gabarit (et non sur l'ordre du parquet) : si un jour
l'ordre des lignes change en amont, la soumission reste correcte. Une soumission ratée coûte 1 essai sur 10 ;
d'où une vérification systématique avant tout envoi.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import TARGETS, TEMPLATE


def load_template() -> pd.DataFrame:
    return pd.read_csv(TEMPLATE)


def write_submission(ids: np.ndarray, valence: np.ndarray, arousal: np.ndarray, path: Path) -> pd.DataFrame:
    """Aligne (id, V, A) sur le gabarit, borne dans [0,1], écrit le CSV puis le vérifie."""
    tpl = load_template()
    pred = pd.DataFrame({"id": ids, TARGETS[0]: valence, TARGETS[1]: arousal}).set_index("id")
    out = pd.DataFrame({"id": tpl["id"].values})
    for t in TARGETS:
        # reindex : NaN si un id du gabarit manque -> détecté par validate() juste après.
        out[t] = np.clip(pred[t].reindex(out["id"]).to_numpy(np.float64), 0.0, 1.0)
    out.to_csv(path, index=False, float_format="%.7f")
    problems = validate(path)
    if problems:
        raise ValueError(f"Soumission invalide {path}: {problems}")
    return out


def validate(path: Path) -> list[str]:
    """Liste des problèmes de format (vide = fichier conforme au gabarit)."""
    tpl = load_template()
    sub = pd.read_csv(path)
    problems = []
    if list(sub.columns) != list(tpl.columns):
        problems.append(f"en-tête {list(sub.columns)} != {list(tpl.columns)}")
        return problems
    if len(sub) != len(tpl):
        problems.append(f"{len(sub)} lignes au lieu de {len(tpl)}")
    elif not np.array_equal(sub["id"].to_numpy(), tpl["id"].to_numpy()):
        problems.append("id différents du gabarit (valeur ou ordre)")
    for t in TARGETS:
        v = sub[t]
        if v.isna().any():
            problems.append(f"{t}: {int(v.isna().sum())} valeurs manquantes")
        if not np.issubdtype(v.dtype, np.number):
            problems.append(f"{t}: type non numérique {v.dtype}")
        elif (v < 0).any() or (v > 1).any():
            problems.append(f"{t}: valeurs hors de [0,1] (min {v.min()}, max {v.max()})")
        elif v.std() == 0:
            problems.append(f"{t}: prédiction constante (R² nul ou indéfini)")
    return problems


def describe(path: Path) -> str:
    """Résumé court d'un fichier de soumission (pour le journal)."""
    sub = pd.read_csv(path)
    parts = [f"{len(sub):,} lignes"]
    for t in TARGETS:
        v = sub[t]
        parts.append(f"{t.split('_')[0]}: moy {v.mean():.4f} σ {v.std():.4f} min {v.min():.4f} max {v.max():.4f}")
    return " | ".join(parts)


class SubmissionWriter:
    """Écrit des soumissions conformes au gabarit y_test_zero.csv et les vérifie (une soumission ratée = 1 essai perdu).

    write(ids, V, A, name) : réalignement par id, bornage [0,1], écriture, validation (exception si non conforme).
    check(name) : liste des problèmes d'un fichier existant (vide = conforme).
    """

    def __init__(self, directory: Path | None = None):
        from .config import SUBMISSIONS

        self.dir = directory or SUBMISSIONS

    def write(self, ids, valence, arousal, name: str) -> Path:
        path = self.dir / f"{name}.csv"
        write_submission(np.asarray(ids), np.asarray(valence), np.asarray(arousal), path)
        return path

    def check(self, name_or_path) -> list[str]:
        p = Path(name_or_path)
        return validate(p if p.suffix == ".csv" else self.dir / f"{p}.csv")
