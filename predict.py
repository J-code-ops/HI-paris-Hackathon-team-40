"""Contrôle du code — prétraitement + inférence de l'élève sur un CSV brut.

Usage : python predict.py --input sample_x_test.csv --output predictions.csv --device auto
        [--model work/models/student_tfidf]

Entrée : n'importe quel CSV au format de x_test_final (id, clean_text, date, source + variables fournies). Le schéma est
vérifié et réparé si besoin (src/tabular.check_schema) : id créés s'ils manquent, source =
"inconnue", **mode texte seul** si des variables tabulaires manquent — chaque réparation est signalée.
Sortie : id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean (valeurs dans [0,1], aucune manquante).
Seul modèle utilisé : l'élève distillé (pas de lexique, pas de professeur, pas d'accès
réseau, aucun modèle pré-entraîné : élève TF-IDF + Ridge entraîné de zéro sur le train).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.student_pipeline import STUDENT_DIR, predict_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="auto", help="auto (GPU si disponible), cuda ou cpu")
    ap.add_argument("--model", default=str(STUDENT_DIR), help="dossier du modèle élève")
    args = ap.parse_args()
    predict_file(Path(args.input), Path(args.output), args.device, Path(args.model))


if __name__ == "__main__":
    main()
