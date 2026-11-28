"""Registre des candidats : chaque note candidate (V, A) sur train et test, avec sa fiche.

Pourquoi : le leaderboard est la seule source d'information sur la vraie cible. Pour comparer des notes
fabriquées de façons très différentes (colonnes fournies, lexique, modèles pré-entraînés, élèves), il faut
qu'elles aient toutes le même format et une fiche qui dise d'où elles viennent. Une soumission peut alors
prendre la valence d'un candidat et l'arousal d'un autre (deux leaderboards indépendants).

Format : work/candidates/<nom>__{train,test}.parquet, colonnes id, V, A (float32, échelle [0,1] « native »
du candidat, non bornée) ; fiche dans work/candidates/registry.json, rendue lisible dans REGISTRY.md.

Familles :
  1 colonnes fournies (variables des organisateurs)   2 lexique humain par morceaux
  3 corpus annoté externe (EmoBank) et combinaisons   4 élève TF-IDF entraîné de zéro
  5 petit réseau entraîné de zéro
Statut (règle du 28/11 : aucun modèle pré-entraîné) : PROPRE (autorisé) ou EXCLU (dépend de XLM-R ou de Qwen ;
gardé dans le registre pour l'historique, jamais soumis ni livré).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import WORK

CANDIDATES = WORK / "candidates"
REGISTRY_JSON = CANDIDATES / "registry.json"
REGISTRY_MD = CANDIDATES / "REGISTRY.md"
FAMILIES = {1: "colonnes fournies", 2: "lexique humain par morceaux", 3: "corpus annoté externe et combinaisons",
            4: "élève TF-IDF entraîné de zéro", 5: "petit réseau entraîné de zéro"}


def _load_registry() -> dict:
    return json.loads(REGISTRY_JSON.read_text()) if REGISTRY_JSON.exists() else {}


def register(name: str, family: int, description: str, resources: str, seconds: float,
             train: pd.DataFrame, test: pd.DataFrame, notes: str = "", status: str = "PROPRE") -> None:
    """Écrit les deux parquets d'un candidat et met à jour le registre (JSON + Markdown)."""
    assert "__" not in name, "le nom ne doit pas contenir '__' (séparateur de fichier)"
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split, df in (("train", train), ("test", test)):
        out = pd.DataFrame({"id": df["id"].to_numpy(np.int64), "V": df["V"].to_numpy(np.float32),
                            "A": df["A"].to_numpy(np.float32)})
        assert out[["V", "A"]].notna().all().all(), f"{name}/{split} : valeurs manquantes"
        out.to_parquet(CANDIDATES / f"{name}__{split}.parquet", index=False)
        stats[split] = {d: {"mean": float(out[d].mean()), "std": float(out[d].std())} for d in "VA"}
    reg = _load_registry()
    assert status in ("PROPRE", "EXCLU")
    reg[name] = {"status": status, "family": family, "description": description, "resources": resources,
                 "seconds": round(float(seconds), 1), "notes": notes, "stats": stats,
                 "created": time.strftime("%Y-%m-%d %H:%M")}
    REGISTRY_JSON.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
    render_markdown(reg)


def set_status(name: str, status: str, reason: str = "") -> None:
    """Change le statut d'un candidat existant (ex. EXCLU) sans toucher à ses fichiers."""
    reg = _load_registry()
    reg[name]["status"] = status
    if reason:
        reg[name]["status_reason"] = reason
    REGISTRY_JSON.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
    render_markdown(reg)


def render_markdown(reg: dict | None = None) -> None:
    reg = reg if reg is not None else _load_registry()
    lines = ["# Registre des candidats", "",
             "Fichier généré par `src/candidates.py` — ne pas éditer à la main. Chaque candidat : "
             "`<nom>__{train,test}.parquet` (id, V, A, échelle native non bornée).", "",
             "Familles : " + " ; ".join(f"**{k}** {v}" for k, v in FAMILIES.items()) + ".", "",
             "Statut : **PROPRE** = autorisé (aucun modèle pré-entraîné) ; **EXCLU** = dépend de XLM-R ou de Qwen, "
             "historique seulement, jamais soumis.", "",
             "| nom | statut | famille | description | ressources externes (licence) | temps | test V moy (σ) | "
             "test A moy (σ) | créé |",
             "|---|---|---|---|---|---|---|---|---|"]
    order = lambda kv: (kv[1].get("status", "PROPRE") != "PROPRE", kv[1]["family"], kv[0])  # noqa: E731
    for name, r in sorted(reg.items(), key=order):
        s = r["stats"]["test"]
        st = r.get("status", "PROPRE")
        lines.append(f"| `{name}` | **{st}** | {r['family']} | {r['description']} | {r['resources']} | {r['seconds']:.0f} s | "
                     f"{s['V']['mean']:.3f} ({s['V']['std']:.3f}) | {s['A']['mean']:.3f} ({s['A']['std']:.3f}) | "
                     f"{r['created']} |")
    notes = [(n, r["notes"]) for n, r in reg.items() if r.get("notes")]
    notes += [(n, "EXCLU : " + r["status_reason"]) for n, r in reg.items() if r.get("status_reason")]
    if notes:
        lines += ["", "## Notes"] + [f"- `{n}` : {t}" for n, t in notes]
    REGISTRY_MD.write_text("\n".join(lines) + "\n")


def load_candidate(name: str, split: str = "test") -> pd.DataFrame:
    path = CANDIDATES / f"{name}__{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"candidat inconnu : {name} (attendu {path})")
    return pd.read_parquet(path)


def list_candidates(status: str | None = "PROPRE") -> list[str]:
    """Noms des candidats ; par défaut seulement les PROPRES (status=None : tous)."""
    return sorted(n for n, r in _load_registry().items() if status is None or r.get("status", "PROPRE") == status)
