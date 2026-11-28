"""T1 — Lexique NRC VAD par morceaux sur clean_text (8 variantes), train et test.

Usage : hackathon-hi/bin/python scripts/04a_t1_nrc_chunks.py [--workers 12]

Calcul en Python pur (dictionnaire + expressions régulières), parallélisé sur les cœurs par
multiprocessing : ~4 200 textes/s par cœur, donc quelques minutes pour 1,24 M textes.
Règles et variantes : voir la docstring de src/lexicon.py.

Sorties : work/teachers/{train,test}_T1.parquet — id, n_words, coverage, puis V_<variante>, A_<variante>
pour les 8 variantes (sent|w128) × (neg0|neg1) × (par1|par0) ; work/teachers/t1_summary.csv (moyenne,
σ et corrélation avec T0 par chambre et par variante).
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PQ_TEST, PQ_TRAIN, TEACHERS  # noqa: E402
from src.data import load  # noqa: E402
from src.lexicon import VARIANTS, load_lexicons, score_batch, variant_name  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    lx = load_lexicons()
    print(f"lexiques : anglais {len(lx['en']):,} mots, français {len(lx['fr']):,} mots", flush=True)
    summary = []
    for split, path in (("train", PQ_TRAIN), ("test", PQ_TEST)):
        t = time.time()
        df = load(path, ["id", "clean_text", "source", "nrc_V_mean", "nrc_A_mean"])
        texts, sources = df["clean_text"].tolist(), df["source"].tolist()
        step = 5_000
        jobs = [(texts[i:i + step], sources[i:i + step]) for i in range(0, len(texts), step)]
        with Pool(args.workers) as pool:          # imap garde l'ordre des lots
            rows = [r for batch in pool.imap(score_batch, jobs, chunksize=1) for r in batch]
        out = pd.DataFrame(rows).astype(np.float32)
        out.insert(0, "id", df["id"].values)
        out.to_parquet(TEACHERS / f"{split}_T1.parquet", index=False)
        print(f"[{split}] {len(df):,} textes en {time.time() - t:.0f} s", flush=True)
        for src in ["TOUTES"] + sorted(df["source"].unique()):
            m = np.ones(len(df), bool) if src == "TOUTES" else (df["source"] == src).to_numpy()
            for c, n, p in VARIANTS:
                name = variant_name(c, n, p)
                for d, t0 in (("V", "nrc_V_mean"), ("A", "nrc_A_mean")):
                    x = out[f"{d}_{name}"].to_numpy(np.float64)[m]
                    summary.append({"split": split, "source": src, "variant": name, "dim": d,
                                    "mean": x.mean(), "std": x.std(),
                                    "corr_T0": np.corrcoef(x, df[t0].to_numpy(np.float64)[m])[0, 1],
                                    "coverage": float(out["coverage"].to_numpy()[m].mean())})
    s = pd.DataFrame(summary)
    s.to_csv(TEACHERS / "t1_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format, "display.max_rows", 200):
        print(s[s.split == "test"].pivot_table(index=["source", "variant"], columns="dim",
                                               values=["mean", "std", "corr_T0"]).to_string())


if __name__ == "__main__":
    main()
