"""Contrôle du code : CSV brut → vérification du schéma → prédiction de l'élève PROPRE → CSV.

Utilisé par `predict.py` et par la section « Contrôle du code » du notebook. Aucun modèle pré-entraîné,
aucun accès réseau : l'élève (work/models/<nom>/) contient tout ce qu'il faut (vocabulaire, poids, moyennes).
Seul modèle utilisé au contrôle : l'élève distillé (pas de lexique ni de professeur).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import TARGETS, WORK
from .tabular import check_schema
from .tfidf_student import TfidfStudent

STUDENT_DIR = WORK / "models" / "student_tfidf"
STUDENT_FILE = "model.joblib"


def load_student(model_dir: Path | None = None, device: str = "auto"):
    """Charge l'élève sauvegardé : TF-IDF (model.joblib, CPU) ou CNN de caractères (model.pt + meta.json).

    Le type est reconnu aux fichiers présents ; torch n'est importé que pour le CNN.
    """
    model_dir = Path(model_dir or STUDENT_DIR)
    if (model_dir / STUDENT_FILE).exists():
        return TfidfStudent.load(model_dir / STUDENT_FILE)
    if (model_dir / "model.pt").exists():
        from .char_cnn import CharCNNStudent

        return CharCNNStudent.load(model_dir, device)
    raise FileNotFoundError(f"aucun élève dans {model_dir} (attendu {STUDENT_FILE} ou model.pt)")


def predict_file(input_csv: Path, output_csv: Path, device: str = "auto", model_dir: Path | None = None,
                 log=print) -> dict:
    """CSV brut → prétraitement → inférence → CSV (id + 2 cibles, valeurs dans [0,1], aucune manquante).

    `device` : auto (GPU si disponible), cuda ou cpu — utilisé par le CNN ; l'élève TF-IDF tourne toujours sur CPU.
    """
    t0 = time.time()
    df = pd.read_csv(input_csv)
    t_read = time.time() - t0
    df, warnings = check_schema(df, log)
    student = load_student(model_dir, device)
    dev = str(getattr(student, "device", "cpu"))
    t_load = time.time() - t0 - t_read
    pred, info = student.predict_df(df, log=log)
    from .final_predictor import apply_final

    pred, fin = apply_final(df, pred, student.meta.get("kind"), Path(model_dir or STUDENT_DIR), log)
    info.update(fin)
    out = pd.DataFrame({"id": pred["id"].values,
                        TARGETS[0]: np.clip(np.nan_to_num(pred["V"].to_numpy(np.float64), nan=0.5), 0, 1),
                        TARGETS[1]: np.clip(np.nan_to_num(pred["A"].to_numpy(np.float64), nan=0.5), 0, 1)})
    assert out[TARGETS].notna().all().all()
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, float_format="%.7f")
    res = {"rows": len(out), "device": dev, "device_requested": device, "student": student.meta.get("kind"),
           "seconds_total": round(time.time() - t0, 2), "seconds_read": round(t_read, 2),
           "seconds_load_model": round(t_load, 2), "schema_warnings": warnings, **info}
    log(f"[predict] {len(out):,} lignes → {output_csv} en {res['seconds_total']} s sur {dev} (élève {res['student']}) "
        f"(lecture {res['seconds_read']} s, chargement du modèle {res['seconds_load_model']} s)")
    return res
