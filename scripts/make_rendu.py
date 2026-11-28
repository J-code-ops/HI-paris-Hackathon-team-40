"""Prépare le dossier de rendu pour HFactory : notebook + poids des élèves PROPRES + code + requirements.txt.

Usage : hackathon-hi/bin/python scripts/make_rendu.py [--out rendu]

Contenu (rien qui dépende d'un modèle pré-entraîné ; aucun lexique sous licence non redistribuable) :
- notebooks/hickathon7_pipeline.ipynb (exécuté) ;
- predict.py, src/ (sans __pycache__), requirements.txt, README.md ;
- work/models/student_tfidf/ (model.joblib + train_report.json) : l'élève du contrôle du code ;
  work/models/student_cnn/ (model.pt + meta.json) : le petit réseau entraîné de zéro (candidat) ;
- work/artifacts/ : objets appris légers (ACP de T4, combinaisons C_clean / C_eq_clean, T2_clean, holdout).
Exclus volontairement : work/external/ (NRC, Warriner, FAN, Bonin, EmoBank : à retélécharger, voir README),
données brutes et parquet (fournis par les organisateurs), archive/ (code EXCLU).
Affiche la taille totale et par élément ; écrit rendu/MANIFEST.txt.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ["notebooks/hickathon7_pipeline.ipynb", "predict.py", "requirements.txt", "README.md", "src",
         "work/models/student_tfidf", "work/models/student_cnn", "work/artifacts/t4_pca_V.json", "work/artifacts/t4_pca_A.json",
         "work/artifacts/c_clean.json", "work/artifacts/c_eq_clean.json", "work/artifacts/t2_clean.joblib",
         "work/artifacts/holdout_train_ids.npy"]


def size(p: Path) -> int:
    return p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "rendu"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    lines = []
    for it in ITEMS:
        src = ROOT / it
        if not src.exists():
            print(f"[absent] {it}", file=sys.stderr)
            continue
        dst = out / it
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, dst)
        lines.append(f"{size(dst) / 2 ** 20:9.2f} Mo  {it}")
    total = size(out)
    lines.append(f"{total / 2 ** 20:9.2f} Mo  TOTAL")
    (out / "MANIFEST.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
