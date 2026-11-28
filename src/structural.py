"""Candidats structurels : ce qui distingue les textes sans regarder leur contenu émotionnel.

Pourquoi : le CCC est calculé sur les 4 chambres mélangées ; une part de la variance de la cible peut être
« entre groupes » (français / anglais, formules de procédure / vraie parole) et T0 peut mal la représenter.
Un candidat structurel soumis calé mesure (par son κ) cette part ; il est presque décorrélé des lexiques à
l'intérieur des chambres, donc complémentaire dans le mélange w* = Σ⁻¹κ.
- S_fr   : indicatrice « texte français » (assemblee, senat).
- S_proc : indicatrice « formule de procédure » (liste de motifs ci-dessous, FR, Communes et Congrès), orientée négativement
  (−1 = procédure) : hypothèse a priori que la procédure est neutre et peu activée ; le signe réel est donné par
  le leaderboard (κ).
Aucun apprentissage : motifs fixés a priori, appliqués à l'identique au train et au test.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

PROC_PATTERNS = [
    # français (Assemblée, Sénat)
    r"^la parole est (à|a) ", r"^quel est l'avis", r"^(avis )?(très )?(favorable|défavorable)\b", r"^(il|elle) est défendue?\b",
    r"^(je le|je la|nous le) retire", r"^défendu", r"^l'amendement .* (est|n'est pas) adopté", r"^je mets aux voix",
    r"^(la séance est (levée|ouverte|suspendue|reprise))", r"^personne ne demande (plus )?(à voter|la parole)",
    r"^le scrutin est (ouvert|clos)", r"^il s'agit d'un amendement (rédactionnel|de coordination)",
    r"^(intervention uniquement disponible en vidéo|\(disponible uniquement en vidéo\))", r"^même avis",
    r"^(sagesse|retrait)\b", r"^l'ordre du jour appelle", r"^(je vous remercie|merci),? (monsieur|madame) (le|la) président",
    # anglais (Communes, Congrès)
    r"^(will|would) the (hon\.|right hon\.|honourable|minister|gentleman|lady)\b.*give way", r"^i (beg to )?move\b",
    r"^i ask unanimous consent", r"^i suggest the absence of a quorum", r"^i yield( back)?\b", r"^mr\. president,? i (ask|suggest|yield)",
    r"^the (clerk will|question is|ayes have it|noes have it)", r"^order[.!]", r"^madam speaker,? i (yield|move|ask)",
    r"^without objection", r"^i reserve the balance of my time", r"^(question put|division)\b",
]
# Congrès américain (consigne C3 bis) : les textes commencent par l'étiquette de l'orateur (« Mr. REID. »,
# « The SPEAKER pro tempore. », « The PRESIDING OFFICER. »), sautée avant de chercher la formule.
SPEAKER_PREFIX = (r"^(?:(?:mr|mrs|ms|miss|madam|dr)\.\s+[a-z'’\- ]+?(?:\s+of\s+[a-z]+(?:\s[a-z]+)?)?\.\s*|"
                  r"the\s+(?:speaker|presiding officer|chair|acting president|clerk|president)[a-z ]*"
                  r"(?:\([^)]*\))?\.\s*)?")
US_START = [r"(mr\.|madam) speaker,? i yield", r"i yield back", r"i yield( myself)?\b", r"i reserve the balance of my time",
            r"i ask unanimous consent", r"without objection", r"the clerk will (report|call the roll|designate)",
            r"the question is on", r"i move to strike the last word", r"the chair recognizes",
            r"(mr\.|madam) president,? i (ask|suggest|yield)", r"i suggest the absence of a quorum", r"is there objection"]
# formules acceptées n'importe où, mais seulement dans un texte court (≤ 30 mots) : sinon un vrai discours qui
# cède la parole « to the gentleman from Texas » serait compté comme procédure
US_ANYWHERE = [r"the gentle(man|woman) from", r"the chair recognizes", r"without objection", r"i yield back",
               r"i reserve the balance of my time", r"i ask unanimous consent"]
PROC_RE = re.compile("|".join(f"(?:{p})" for p in PROC_PATTERNS), re.IGNORECASE)
US_START_RE = re.compile(SPEAKER_PREFIX + "(?:" + "|".join(US_START) + ")", re.IGNORECASE)
US_ANY_RE = re.compile("|".join(US_ANYWHERE), re.IGNORECASE)
FR = ("assemblee", "senat")


def is_procedural(texts: pd.Series) -> np.ndarray:
    """True si le texte commence par une formule de procédure (motifs a priori, insensibles à la casse)."""
    t = texts.fillna("").str.strip().str.replace("’", "'", regex=False)
    base = t.apply(lambda x: bool(PROC_RE.search(x))).to_numpy()
    us = t.apply(lambda x: bool(US_START_RE.match(x))).to_numpy()
    short = t.str.split().str.len().fillna(0).to_numpy() <= 30
    anyw = t.apply(lambda x: bool(US_ANY_RE.search(x))).to_numpy() & short
    return base | us | anyw


def structural_scores(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """{"S_fr": 0/1, "S_proc": −1 (procédure) / 0} par texte — mêmes valeurs pour V et A."""
    return {"S_fr": df["source"].isin(FR).to_numpy(np.float64),
            "S_proc": -is_procedural(df["clean_text"]).astype(np.float64)}
