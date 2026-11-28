"""Découpage simple des textes en morceaux (phrases ou fenêtres de mots) et agrégation pondérée par la taille.

Règle du 28/11 : aucun tokenizer issu d'un modèle pré-entraîné. Les morceaux sont donc définis avec des
expressions régulières : un « mot » est une suite de lettres (apostrophes internes gardées), une phrase se
termine par . ! ? … ou un saut de ligne, sauf après une abréviation courante (« M. », « Mr. »).
La note d'un texte = moyenne des notes de ses morceaux pondérée par leur nombre de mots : c'est notre meilleure
hypothèse sur la construction de la cible (« chunks_weighted_mean »).
"""
from __future__ import annotations

import re

import numpy as np

WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
SENT_END_RE = re.compile(r"[.!?…]+|\n")
SENT_PAREN_RE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
SENT_ABBREVIATIONS = {"m", "mm", "mme", "mmes", "mlle", "mr", "mrs", "ms", "dr", "st", "no", "nos", "vs", "etc", "art",
                 "cf", "p", "pp", "sen", "rep", "gen", "gov", "hon", "jr", "sr"}


def split_sentences(text: str, drop_parentheses: bool = True) -> list[str]:
    """Phrases d'un texte (chaînes non vides). Les parenthèses (didascalies) sont retirées par défaut."""
    if drop_parentheses:
        text = SENT_PAREN_RE.sub(" ", text)
    out, start = [], 0
    for m in SENT_END_RE.finditer(text):
        before = text[start:m.start()]
        last = WORD_RE.findall(before[-12:])
        # « M. Dupont » : le point d'une abréviation n'est pas une fin de phrase
        if m.group(0) == "." and last and last[-1].lower() in SENT_ABBREVIATIONS:
            continue
        seg = text[start:m.end()].strip()
        if WORD_RE.search(seg):
            out.append(seg)
        start = m.end()
    tail = text[start:].strip()
    if WORD_RE.search(tail):
        out.append(tail)
    return out


def n_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def word_windows(text: str, size: int = 128) -> list[str]:
    """Fenêtres consécutives de `size` mots (sans chevauchement), recollées en chaînes."""
    w = WORD_RE.findall(text)
    return [" ".join(w[i:i + size]) for i in range(0, len(w), size)] or [""]


def explode_sentences(texts: list[str], drop_parentheses: bool = True) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Toutes les phrases de tous les textes : (phrases, indice du texte, poids = nombre de mots)."""
    sents, idx, w = [], [], []
    for i, t in enumerate(texts):
        for s in split_sentences(t, drop_parentheses):
            sents.append(s); idx.append(i); w.append(n_words(s))
    return sents, np.asarray(idx, np.int64), np.asarray(w, np.float64)


def aggregate(scores: np.ndarray, text_index: np.ndarray, weights: np.ndarray, n_texts: int) -> np.ndarray:
    """Moyenne des notes des morceaux pondérée par leur taille, par texte ; NaN pour un texte sans morceau.

    scores : (n_morceaux, k) ; renvoie (n_texts, k) en float64.
    """
    scores = np.asarray(scores, np.float64).reshape(len(text_index), -1)
    num = np.zeros((n_texts, scores.shape[1]))
    den = np.zeros(n_texts)
    np.add.at(num, text_index, scores * weights[:, None])
    np.add.at(den, text_index, weights)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den[:, None]
