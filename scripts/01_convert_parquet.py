"""Étape 1 — Conversion de x_train_final.csv et x_test_final.csv en parquet float32 (work/).

Usage : hackathon-hi/bin/python scripts/01_convert_parquet.py

Après conversion, le script relit les parquet et vérifie les faits de CLAUDE.md (nombre de lignes, plage et
unicité des id, 93 203 lignes par chambre au test). Il écrit aussi un bilan JSON (work/logs/01_convert.json)
avec les valeurs manquantes et les plages de variables, pour repérer d'éventuelles valeurs anormales.
Il s'arrête en erreur si un fait attendu n'est pas vérifié : mieux vaut casser ici que plus loin.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import EXPECTED, LOGS, PQ_TEST, PQ_TRAIN, RAW_TEST, RAW_TRAIN, SOURCE_COL  # noqa: E402
from src.data import csv_to_parquet  # noqa: E402


def check(path: Path, split: str) -> dict:
    """Contrôles de cohérence d'un parquet converti ; renvoie un résumé chiffré."""
    t = pq.read_table(path)
    exp = EXPECTED[split]
    ids = t["id"].to_numpy()
    src = t[SOURCE_COL].value_counts().to_pylist()
    per_source = {d["values"]: d["counts"] for d in src}
    text_len = pc.utf8_length(t["clean_text"]).to_numpy()
    out = {
        "rows": t.num_rows,
        "id_min": int(ids.min()), "id_max": int(ids.max()),
        "id_unique": bool(len(np.unique(ids)) == len(ids)),
        "id_sorted": bool(np.all(np.diff(ids) > 0)),
        "per_source": per_source,
        "empty_texts": int((text_len == 0).sum()),
        "date_nulls": int(t["date"].null_count),
    }
    # Valeurs manquantes et plages des variables numériques.
    nulls, ranges = {}, {}
    for name in t.schema.names[4:]:
        col = t[name]
        if col.null_count:
            nulls[name] = int(col.null_count)
        arr = col.to_numpy(zero_copy_only=False)
        ranges[name] = [float(np.nanmin(arr)), float(np.nanmax(arr))]
    out["n_feature_cols_with_nulls"] = len(nulls)
    out["nulls"] = nulls
    out["ranges"] = ranges
    # Contrôles bloquants (faits de CLAUDE.md).
    problems = []
    if out["rows"] != exp["n"]:
        problems.append(f"lignes {out['rows']} != {exp['n']}")
    if (out["id_min"], out["id_max"]) != (exp["id_min"], exp["id_max"]):
        problems.append(f"plage d'id {out['id_min']}-{out['id_max']}")
    if not out["id_unique"]:
        problems.append("id dupliqués")
    if "per_source" in exp and any(v != exp["per_source"] for v in per_source.values()):
        problems.append(f"lignes par chambre {per_source}")
    out["problems"] = problems
    return out


def main() -> None:
    report = {}
    for split, raw, dst in (("train", RAW_TRAIN, PQ_TRAIN), ("test", RAW_TEST, PQ_TEST)):
        print(f"[{split}] conversion {raw.name} -> {dst}")
        report[split] = {"conversion": csv_to_parquet(raw, dst)}
        report[split]["check"] = check(dst, split)
        c = report[split]["check"]
        print(f"[{split}] {report[split]['conversion']}")
        print(f"[{split}] lignes={c['rows']:,} id={c['id_min']}..{c['id_max']} uniques={c['id_unique']} "
              f"triés={c['id_sorted']} chambres={c['per_source']} textes vides={c['empty_texts']} "
              f"colonnes avec NaN={c['n_feature_cols_with_nulls']} problèmes={c['problems'] or 'aucun'}")
    (LOGS / "01_convert.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if any(report[s]["check"]["problems"] for s in report):
        sys.exit("ERREUR : un fait de CLAUDE.md n'est pas vérifié, voir work/logs/01_convert.json")


if __name__ == "__main__":
    main()
