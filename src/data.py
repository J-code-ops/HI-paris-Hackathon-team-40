"""Lecture des CSV bruts et conversion en parquet.

Choix techniques (détaillés dans work/JOURNAL.md) :
- **pyarrow.csv.open_csv en flux** plutôt que pandas.read_csv(chunksize=…) : le parseur C++ multi-thread est
  plusieurs fois plus rapide, et on écrit chaque bloc dès qu'il est lu, donc la mémoire reste bornée (~quelques
  centaines de Mo) quelle que soit la taille du fichier (1,9 Go pour le train).
- **Types imposés** : id en int64, textes/date/source en chaîne, les 214 variables en float32. On impose les
  types au lieu de les laisser inférer, car l'inférence se fait sur le premier bloc seulement : une colonne
  entière dans ce bloc puis décimale plus loin ferait échouer la lecture (ou produirait du float64).
  float32 suffit largement (les CSV ont ~9 chiffres significatifs, soit la précision float32) et divise la
  taille par deux.
- **newlines_in_values=True** : les discours peuvent contenir des retours à la ligne entre guillemets.
- **Compression zstd** : bon compromis taille / vitesse de relecture.
"""
from __future__ import annotations

import time
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .config import DATE_COL, ID_COL, META_COLS, SOURCE_COL, TEXT_COL


def read_header(csv_path: Path) -> list[str]:
    """Renvoie la liste des colonnes du CSV sans lire les données."""
    with open(csv_path, "r", encoding="utf-8") as f:
        return f.readline().rstrip("\n").rstrip("\r").split(",")


def column_types(columns: list[str]) -> dict[str, pa.DataType]:
    """Types arrow imposés : métadonnées explicites, toutes les autres colonnes en float32."""
    types = {ID_COL: pa.int64(), TEXT_COL: pa.string(), DATE_COL: pa.string(), SOURCE_COL: pa.string()}
    for c in columns:
        if c not in types:
            types[c] = pa.float32()
    return types


def csv_to_parquet(csv_path: Path, out_path: Path, block_size: int = 64 << 20, log=print) -> dict:
    """Convertit un CSV en parquet par blocs de `block_size` octets.

    Renvoie un petit bilan (lignes, temps, taille) pour le journal.
    """
    t0 = time.time()
    columns = read_header(csv_path)
    reader = pacsv.open_csv(
        csv_path,
        read_options=pacsv.ReadOptions(block_size=block_size, use_threads=True),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        # Chaîne vide = valeur manquante pour les nombres ; pour le texte, on garde la chaîne vide telle quelle
        # (on imite la cible : un texte vide reste un texte vide, il n'est pas « nettoyé »).
        convert_options=pacsv.ConvertOptions(column_types=column_types(columns), strings_can_be_null=False),
    )
    tmp = out_path.with_suffix(".parquet.tmp")
    writer = None
    n = 0
    for i, batch in enumerate(reader):
        table = pa.Table.from_batches([batch])
        if writer is None:
            writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
        writer.write_table(table, row_group_size=100_000)
        n += table.num_rows
        if i % 5 == 0:
            log(f"  {csv_path.name}: {n:,} lignes lues ({time.time() - t0:.0f} s)")
    writer.close()
    # Renommage atomique : un parquet présent est forcément complet (utile si le script est interrompu).
    tmp.replace(out_path)
    return {
        "rows": n,
        "seconds": round(time.time() - t0, 1),
        "size_mb": round(out_path.stat().st_size / 2**20, 1),
        "n_columns": len(columns),
    }


def load(path: Path, columns: list[str] | None = None):
    """Charge un parquet en DataFrame pandas (seulement les colonnes demandées : lecture colonne par colonne)."""
    return pq.read_table(path, columns=columns).to_pandas()


def load_pool(teacher: str, extra_columns: list[str] | None = None):
    """Corpus de l'élève = train ∪ test, avec la pseudo-note du professeur `teacher` (colonnes V, A).

    Les pseudo-notes sont lues dans work/teachers/{split}_{teacher}.parquet et jointes par id (pas par position),
    pour rester correct même si l'ordre des lignes changeait.
    """
    import pandas as pd

    from .config import PQ_TEST, PQ_TRAIN, TEACHERS

    cols = [ID_COL, TEXT_COL, SOURCE_COL] + (extra_columns or [])
    parts = []
    for split, path in (("train", PQ_TRAIN), ("test", PQ_TEST)):
        df = load(path, cols)
        y = pd.read_parquet(TEACHERS / f"{split}_{teacher}.parquet")
        df = df.merge(y, on=ID_COL, how="left", validate="one_to_one")
        df["split"] = split
        parts.append(df)
    pool = pd.concat(parts, ignore_index=True)
    assert pool[["V", "A"]].notna().all().all(), "pseudo-note manquante pour certains id"
    return pool


def feature_columns(path: Path) -> list[str]:
    """Liste des 214 variables numériques (tout sauf les métadonnées)."""
    return [c for c in pq.read_schema(path).names if c not in META_COLS]


class DataLoader:
    """Accès aux données du projet : conversion CSV → parquet, lecture par colonnes, corpus train ∪ test.

    convert() : (re)crée work/{train,test}.parquet depuis les CSV bruts (float32, lecture en flux).
    train(cols) / test(cols) : DataFrame des colonnes demandées (lecture colonne par colonne : rapide).
    pool(teacher) : corpus de l'élève (train ∪ test) avec la pseudo-note `teacher` (colonnes V, A).
    """

    def __init__(self):
        from .config import PQ_TEST, PQ_TRAIN, RAW_TEST, RAW_TRAIN

        self.paths = {"train": (RAW_TRAIN, PQ_TRAIN), "test": (RAW_TEST, PQ_TEST)}

    def convert(self, log=print) -> dict:
        return {s: csv_to_parquet(raw, pq_, log=log) for s, (raw, pq_) in self.paths.items()}

    def get(self, split: str, columns: list[str] | None = None):
        return load(self.paths[split][1], columns)

    def train(self, columns: list[str] | None = None):
        return self.get("train", columns)

    def test(self, columns: list[str] | None = None):
        return self.get("test", columns)

    def pool(self, teacher: str, extra_columns: list[str] | None = None):
        return load_pool(teacher, extra_columns)

    def features(self) -> list[str]:
        return feature_columns(self.paths["train"][1])
