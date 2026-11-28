# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.
# License: LGPL-3.0
"""Variables interprétables pour le site « Parliament Pulse » (explications SHAP, thèmes, équité).

Le site explique un modèle par un substitut LightGBM ajusté sur des variables **lisibles**. Ce module ajoute
aux 214 variables fournies quelques variables calculées à partir des seules entrées (aucune cible) :
- ``text_norm`` : texte légèrement normalisé (mojibake, points de suspension, apostrophes), indices
  émotionnels conservés (casse, « ! », « ? ») ;
- ``stage_*`` : réactions de l'hémicycle entre parenthèses (« (Applaudissements…) ») ;
- ``text_speech`` : texte sans didascalies ni préfixe d'orateur américain (« Mr. REID. ») ; ``speaker_title``
  garde le titre (Mr / Mrs / Ms / Madam), seulement pour les audits d'équité ;
- ``n_words``, ``is_very_short``, ``n_exclam``, ``n_question``, ``caps_words``, ``is_procedural`` ;
- ``year`` et cycle électoral (``legislature_idx``, ``days_since_election``, ``days_to_election``) ;
- ``theme_*`` et ``theme_dominant`` : dictionnaire thématique des organisateurs (10 thèmes FR / EN) ;
- ``lang`` et ``cv_group`` (même texte → même groupe, pour un holdout groupé comme dans ``src/split.py``).

Tout est calculé ligne par ligne : la même fonction s'applique au train et au test (règle 3 du projet).
Point d'entrée : :func:`site_features`.
"""
from __future__ import annotations

import re
import unicodedata
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import DATE_COL, ID_COL, ROOT, SOURCE_COL, TEXT_COL
from .structural import is_procedural

LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
THEMES_FILE = ROOT / "dictionnaire_thematiques_parlement.xlsx"

# --------------------------------------------------------------------------- normalisation légère

_MOJIBAKE = re.compile(r"Ã.|â€|Â")
_WS = re.compile(r"\s+")
# L'Assemblée a changé la façon d'écrire la reprise après une interruption (« …mot » / « … mot ») : on unifie
# en « ... mot » pour ne pas créer une fausse tendance temporelle.
_ELLIPSIS_WORD = re.compile(r"\.\.\.\s*(?=\w)")


def _fix_mojibake(s: str) -> str:
    """Corrige les artefacts UTF-8 lus en latin-1 (« vis-Ã -vis » → « vis-à-vis ») ; ~0,01 % des lignes."""
    if not _MOJIBAKE.search(s):
        return s
    try:
        return s.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s.replace("Ã ", "à ").replace("Â", "")


def normalize_text(s: str) -> str:
    """Normalisation légère qui garde les indices émotionnels (casse, « ! », « ? », « ... »)."""
    s = _fix_mojibake(s)
    s = s.replace("…", "...").replace("’", "'").replace("‘", "'").replace(" ", " ")
    s = _ELLIPSIS_WORD.sub("... ", s)
    return _WS.sub(" ", s).strip()


def text_group(s: pd.Series) -> np.ndarray:
    """Identifiant de groupe : textes identiques (minuscules, sans ponctuation) → même groupe."""
    key = s.str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()
    return pd.util.hash_pandas_object(key, index=False).to_numpy()


# --------------------------------------------------------------------------- didascalies (France)

# Les comptes rendus français insèrent la réaction de la salle entre parenthèses : ce sont des réactions AU
# discours, un signal de contexte fort, mais pas des mots prononcés.
FR_REACTIONS = {
    "applause": r"applaudissements",
    "protest": r"exclamations|protestations|murmures|huées|vives? (?:réactions|protestations)",
    "laughter": r"sourires|rires",
    "interrupt": r"interruptions?|brouhaha|bruit",
    "same_moves": r"mêmes mouvements",
    "vote": r"adopt[ée]|scrutin|mis aux voix",
    "session": r"séance est (?:ouverte|suspendue|reprise|levée)",
}
_PAREN = re.compile(r"\(([^()]{2,300})\)")
_FR_REACTION_ANY = re.compile("|".join(FR_REACTIONS.values()), re.I)


def stage_direction_features(text: pd.Series) -> pd.DataFrame:
    """Compte les réactions par type (``stage_<type>``) et au total (``stage_total``)."""
    blocks = text.str.findall(_PAREN).map(lambda b: " ".join(b).lower())
    out = pd.DataFrame({f"stage_{k}": blocks.str.count(v) for k, v in FR_REACTIONS.items()},
                       index=text.index).astype("int16")
    out["stage_total"] = out.sum(axis=1).astype("int16")
    return out


def strip_stage_directions(text: pd.Series) -> pd.Series:
    """Retire les parenthèses de réaction : il ne reste que les mots prononcés."""
    def _strip(s: str) -> str:
        return _PAREN.sub(lambda m: " " if _FR_REACTION_ANY.search(m.group(1)) else m.group(0), s)
    return text.map(_strip).str.replace(_WS, " ", regex=True).str.strip()


# --------------------------------------------------------------------------- préfixe d'orateur (États-Unis)

_US_SPEAKER = re.compile(
    r"^(?P<title>Mr|Mrs|Ms|Madam)\.?\s+(?P<name>[A-Z][A-Za-z'\-]+(?: of [A-Z][a-z]+(?: [A-Z][a-z]+)?)?)\.\s*")


def split_us_speaker(text: pd.Series) -> pd.DataFrame:
    """Sépare le préfixe « Mr. REID. » (97,6 % des lignes US) : ``speaker_title`` et ``text_body``.

    Le titre ne sert qu'aux audits d'équité ; aucun résultat n'est publié par personne (règlement, art. 7bis).
    """
    m = text.str.extract(_US_SPEAKER)
    return pd.DataFrame({"speaker_title": m["title"], "text_body": text.str.replace(_US_SPEAKER, "", regex=True)})


# --------------------------------------------------------------------------- forme du texte et dates

def shape_features(text: pd.Series) -> pd.DataFrame:
    """Variables de forme simples, absentes des variables fournies."""
    n_words = text.str.count(r"\w+")
    return pd.DataFrame({
        "n_words": n_words.astype("int32"),
        "is_very_short": (n_words <= 4).astype("int8"),
        "n_exclam": text.str.count("!").astype("int16"),
        "n_question": text.str.count(r"\?").astype("int16"),
        "caps_words": text.str.count(r"\b[A-ZÀ-Ý]{3,}\b").astype("int16"),
        "starts_continuation": text.str.match(r"^\s*(?:\.\.\.|,|[a-zà-ÿ])").astype("int8"),
        "ends_suspension": text.str.contains(r"\.\.\.\s*$").astype("int8"),
    }, index=text.index)


ELECTIONS = {
    "assemblee": ["1997-06-01", "2002-06-16", "2007-06-17", "2012-06-17", "2017-06-18", "2022-06-19", "2024-07-07"],
    "senat": ["1995-09-24", "1998-09-27", "2001-09-23", "2004-09-26", "2008-09-21", "2011-09-25",
              "2014-09-28", "2017-09-24", "2020-09-27", "2023-09-24", "2026-09-27"],
    "uk_commons": ["1987-06-11", "1992-04-09", "1997-05-01", "2001-06-07", "2005-05-05", "2010-05-06",
                   "2015-05-07", "2017-06-08", "2019-12-12", "2024-07-04"],
    "us_congress": [f"{y}-11-0{5 if y % 4 else 8}" for y in range(1992, 2027, 2)],  # ≈ 1er mardi de novembre
}


def date_features(date: pd.Series, source: pd.Series) -> pd.DataFrame:
    """Année et cycle électoral (numéro de législature, jours depuis / avant l'élection)."""
    d = pd.to_datetime(date, errors="coerce")
    # quelques dates sont invalides (ex. « 2015-00-26 », mois 00) : on garde l'année lue dans la chaîne
    year = d.dt.year.fillna(pd.to_numeric(date.astype(str).str[:4], errors="coerce"))
    out = pd.DataFrame({"year": year}, index=date.index).astype("float32")
    for c in ("legislature_idx", "days_since_election", "days_to_election"):
        out[c] = np.float32(np.nan)
    for src, dates in ELECTIONS.items():
        m = (source == src).to_numpy() & d.notna().to_numpy()
        if not m.any():
            continue
        e = pd.to_datetime(pd.Series(dates)).to_numpy()
        x = d[m].to_numpy()
        idx = np.searchsorted(e, x, side="right")  # nombre d'élections à cette date ou avant
        prev, nxt = e[np.clip(idx - 1, 0, len(e) - 1)], e[np.clip(idx, 0, len(e) - 1)]
        out.loc[m, "legislature_idx"] = idx
        out.loc[m, "days_since_election"] = np.where(idx > 0, (x - prev) / np.timedelta64(1, "D"), np.nan)
        out.loc[m, "days_to_election"] = np.where(idx < len(e), (nxt - x) / np.timedelta64(1, "D"), np.nan)
    return out


# --------------------------------------------------------------------------- thèmes (dictionnaire officiel)

LANG_COL = {"fr": "Terme (FR)", "en": "English"}
POLYSEMOUS_WEIGHT = 0.5  # terme signalé polysémique par les organisateurs (« emploi », « budget »…)


def _slug(name: str) -> str:
    """« 01 Économie & emploi » → « economie_emploi »."""
    s = unicodedata.normalize("NFKD", re.sub(r"^\d+\s*", "", name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]+", "_", s.lower()).strip("_")


def _pattern(terms: pd.DataFrame) -> re.Pattern | None:
    """Une seule expression régulière par ensemble de termes (plus longs d'abord, pluriel -s/-x toléré)."""
    if terms.empty:
        return None
    parts = []
    for t, expr in sorted(zip(terms.term, terms.is_expression), key=lambda x: -len(x[0])):
        esc = re.escape(t.lower()).replace("\\ ", r"\s+").replace("'", "['’]")
        parts.append(esc if expr else esc + r"(?:s|x)?")
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)")


@lru_cache(maxsize=1)
def theme_patterns(path: str = str(THEMES_FILE)) -> dict:
    """{(langue, thème): (regex des termes stricts, regex des termes polysémiques)}, compilées une fois."""
    rows = []
    for sheet, df in pd.read_excel(path, sheet_name=None, header=2).items():
        for _, r in df.dropna(subset=[LANG_COL["fr"]]).iterrows():
            for lang, col in LANG_COL.items():
                if isinstance(r[col], str) and r[col].strip():
                    rows.append({"theme": _slug(sheet), "lang": lang, "term": r[col].strip(),
                                 "is_expression": r["Type"] == "expression", "polysemous": r["Polysémique"] == "oui"})
    d = pd.DataFrame(rows)
    return {(lg, th): (_pattern(g[~g.polysemous]), _pattern(g[g.polysemous])) for (lg, th), g in d.groupby(["lang", "theme"])}


def theme_features(text: pd.Series, lang: pd.Series) -> pd.DataFrame:
    """Score par thème (``theme_<slug>`` : nombre pondéré de termes) et thème dominant (« none » si aucun)."""
    comp = theme_patterns()
    themes = sorted({t for _, t in comp})
    low = text.fillna("").str.lower()
    scores = pd.DataFrame(0.0, index=text.index, columns=[f"theme_{t}" for t in themes], dtype="float32")
    for lg in sorted(lang.dropna().unique()):
        m = (lang == lg).to_numpy()
        for t in themes:
            strict, poly = comp.get((lg, t), (None, None))
            s = np.zeros(m.sum(), dtype=np.float32)
            if strict is not None:
                s += low[m].str.count(strict).to_numpy()
            if poly is not None:
                s += POLYSEMOUS_WEIGHT * low[m].str.count(poly).to_numpy()
            scores.loc[m, f"theme_{t}"] = s
    total = scores.sum(axis=1)
    scores["theme_dominant"] = scores.idxmax(axis=1).str.removeprefix("theme_").where(total > 0, "none")
    return scores


# --------------------------------------------------------------------------- point d'entrée

def site_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute toutes les variables du site à un DataFrame brut (id, clean_text, date, source + 214 variables)."""
    out = df.copy()
    src = out[SOURCE_COL].astype(str)
    out[SOURCE_COL] = src
    out["lang"] = src.map(LANG).fillna("en")
    out["text_norm"] = out[TEXT_COL].fillna("").astype(str).map(normalize_text)
    out = out.join(stage_direction_features(out["text_norm"]))
    speech = strip_stage_directions(out["text_norm"])
    us = split_us_speaker(speech)
    is_us = src.eq("us_congress")
    out["speaker_title"] = us["speaker_title"].where(is_us)
    out["text_speech"] = speech.where(~is_us, us["text_body"])
    out["cv_group"] = text_group(out["text_speech"])
    out = out.join(shape_features(out["text_speech"]))
    out["is_procedural"] = is_procedural(out[TEXT_COL]).astype("int8")
    out = out.join(date_features(out[DATE_COL], src))
    try:
        out = out.join(theme_features(out["text_speech"], out["lang"]))
    except FileNotFoundError as e:  # dictionnaire absent : le site s'affiche sans la section thèmes
        warnings.warn(f"variables de thème ignorées : {e}")
    return out


def load_split(path: Path, ids: np.ndarray | None = None) -> pd.DataFrame:
    """Lit un parquet converti (``work/{train,test}.parquet``), seulement les lignes ``ids`` si donné, et ajoute
    les variables du site. Le filtre est appliqué à la lecture (pyarrow), sans charger tout le train."""
    filters = [(ID_COL, "in", list(map(int, ids)))] if ids is not None else None
    df = pq.read_table(path, filters=filters).to_pandas()
    return site_features(df.reset_index(drop=True))


# --------------------------------------------------------------------------- confidentialité : noms de personnes

_TOK = re.compile(r"\w[\w'\-]*|[.!?;:]")
FIRST_NAMES = set(
    "valérie marie catherine isabelle nathalie sophie christine sylvie martine françoise anne monique brigitte "
    "annie michèle laurence caroline sandrine danielle élisabeth jean pierre michel philippe alain patrick nicolas "
    "christophe françois éric olivier bernard jacques daniel gérard yves paul andré marc mathilde "
    "john james robert michael william david richard thomas mary patricia jennifer linda elizabeth barbara susan "
    "jessica sarah karen nancy margaret kirsty".split())


# Titres et institutions : toujours en majuscule, mais ce ne sont pas des noms de personnes.
NOT_NAMES = set(
    "mr mrs ms madam sir mister speaker president président présidente minister ministre ministers secretary "
    "chancellor house government gouvernement parliament parlement senate sénat congress assemblée nationale "
    "chamber committee commission bill act member members chair chairman friend lords commons state states "
    "union european europe france britain kingdom america american british french republic république".split())


# Abréviations suivies d'un point qui ne termine pas la phrase (« Mr. WARNER », « M. Mercier »).
ABBREV = {"mr", "mrs", "ms", "m", "mm", "mme", "mlle", "dr", "st", "hon", "sen", "rep", "gen", "col", "prof"}


class NameGuard:
    """Repère les noms de personnes à partir du TRAIN seulement, pour n'en afficher aucun sur le site.

    Règle : un mot est un nom possible s'il apparaît en majuscule en milieu de phrase et presque jamais en
    minuscules dans le train (< ``min_lower`` fois), hors titres et institutions (``NOT_NAMES``), plus une liste
    de prénoms courants. Ainsi « Blackman », « Panot » ou « WARNER » sont écartés, mais pas « House » ni « Paris »
    (lieux et institutions ne désignent pas une personne).
    """

    def __init__(self, texts: pd.Series, min_lower: int = 5):
        cap, low = {}, {}
        for t in texts.fillna(""):
            boundary, prev = True, ""
            for tok in _TOK.findall(t):
                if tok in ".!?;:":
                    boundary = tok != "." or prev not in ABBREV
                    continue
                prev = tok.lower()
                if not boundary and tok[0].isalpha():
                    d = cap if tok[0].isupper() else low
                    d[tok.lower()] = d.get(tok.lower(), 0) + 1
                boundary = False
        self.low, self.min_lower = low, min_lower
        # mots déjà vus en majuscule et rares en minuscules : sert à filtrer les listes de termes (coefficients)
        self.names = {w for w in cap if self._rare(w)} | FIRST_NAMES

    def _rare(self, w: str) -> bool:
        return w not in NOT_NAMES and self.low.get(w, 0) < self.min_lower

    def _is_name(self, tok: str, boundary: bool) -> bool:
        w = tok.lower()
        return w in FIRST_NAMES or (not boundary and tok[0].isupper() and self._rare(w))

    def has_name(self, text: str) -> bool:
        """Vrai si l'extrait contient (peut-être) un nom de personne."""
        boundary, prev = True, ""
        for tok in _TOK.findall(text):
            if tok in ".!?;:":
                boundary = tok != "." or prev not in ABBREV
                continue
            if tok[0].isalpha() and self._is_name(tok, boundary):
                return True
            boundary, prev = False, tok.lower()
        return False

    def mask(self, text: str) -> str:
        """Remplace par « [name] » chaque mot qui est (peut-être) un nom de personne."""
        out, boundary, prev = [], True, ""
        for tok in re.findall(r"\w[\w'\-]*|\W+", text):
            if tok[:1].isalpha():
                w = tok.lower()
                if self._is_name(tok, boundary):
                    tok = "[name]"
                boundary, prev = False, w
            elif re.search(r"[!?;:]", tok) or ("." in tok and prev not in ABBREV):
                boundary = True
            out.append(tok)
        return "".join(out)
