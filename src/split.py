"""Découpage holdout commun à tous les benchmarks des élèves — tiré du TRAIN uniquement.

Règle du 28/11 (organisateurs) : x_test_final sert uniquement à l'inférence ; tout ce qui s'apprend ou se règle,
holdout compris, se fait sur le train. (Avant le 28/11, le holdout était tiré dans train ∪ test :
work/artifacts/holdout_ids.npy, conservé pour l'historique et plus utilisé.)
On mesure ici « à quel point l'élève reproduit le professeur sur des textes jamais vus », pas la qualité vis-à-vis
de la vraie cible (inconnue).

Découpage **par groupe de textes identiques** (constat du 28/11) : aucun texte du test n'apparaît mot pour mot
dans le train (0 % de recouvrement dans les 4 chambres), alors que 24-38 % des textes français sont des doublons
(« Quel est l'avis du Gouvernement ? » ×21 190 dans le train, absent du test ; « Très bien ! » ×8 185 dans le test,
absent du train). Les organisateurs ont donc séparé train et test par texte distinct. Le holdout imite ce
découpage : on tire 5 % des textes **distincts** du train, et toutes leurs occurrences vont au holdout. Sinon,
un élève qui mémorise les formules répétées paraîtrait bien meilleur sur le holdout qu'il ne le sera sur le test.

Le tirage est fait une seule fois et sauvegardé (work/artifacts/holdout_train_ids.npy) : tous les élèves sont
évalués exactement sur les mêmes textes, donc comparables.
"""
from __future__ import annotations

import numpy as np

from .config import ARTIFACTS, SEED

HOLDOUT_FRAC = 0.05
HOLDOUT_PATH = ARTIFACTS / "holdout_train_ids.npy"


def holdout_ids(train_ids: np.ndarray | None = None, texts=None) -> np.ndarray:
    """Renvoie (et crée la première fois) les id du holdout : 5 % des textes distincts du train, groupés.

    Création : `train_ids` et `texts` (même ordre) sont nécessaires ; ensuite le fichier sauvegardé est relu.
    """
    if HOLDOUT_PATH.exists():
        return np.load(HOLDOUT_PATH)
    import pandas as pd

    assert train_ids is not None and texts is not None, "première création : donner les id et les textes du train"
    assert np.max(train_ids) < 869_896, "le holdout se tire dans le train seulement (règle du 28/11)"
    h = pd.util.hash_pandas_object(pd.Series(texts), index=False).to_numpy()   # même texte → même groupe
    uniq = np.unique(h)
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(uniq, size=int(round(HOLDOUT_FRAC * len(uniq))), replace=False)
    ids = np.sort(np.asarray(train_ids)[np.isin(h, chosen)])
    np.save(HOLDOUT_PATH, ids)
    return ids


def train_sample(pool_ids: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
    """Sous-échantillon aléatoire reproductible de n id hors holdout (mêmes n premiers pour tout n : emboîtés)."""
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(pool_ids)
    return np.sort(perm[:n])
