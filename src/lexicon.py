"""T1 — Lexique NRC VAD appliqué par morceaux à `clean_text` (langue d'origine), agrégé comme la cible.

Ressources : NRC VAD Lexicon v2.1 (Mohammad, 2025 ; 54 801 termes anglais notés sur [−1,1]) et NRC VAD
Lexicon v1 (Mohammad, ACL 2018) pour sa traduction automatique en français (Google Translate, août 2022).
Licence : usage libre pour la recherche et l'enseignement non commerciaux, citation obligatoire,
**redistribution interdite** → le lexique reste dans work/external/ et n'est copié dans aucun livrable.

Pourquoi la v2.1 : test sur 2 000 textes anglais (journal, étape 4a) — la moyenne des notes v2.1 ramenées à
[0,1] par (v+1)/2 reproduit `nrc_V_mean` des organisateurs à r = 0,94 et leur couverture (0,71 contre 0,72),
alors que la v1 ne donne que r ≈ 0,6 et une couverture de 0,40. Les organisateurs ont donc utilisé la v2.1.
Français : la v2.1 n'a pas de traduction ; on prend les paires (anglais, français) de la traduction v1 et on
donne à chaque mot français la note **v2.1** de son mot anglais d'origine (moyenne si plusieurs mots anglais
ont la même traduction) → même échelle dans les deux langues.

Différence avec T0 : T0 est calculé par les organisateurs sur une traduction anglaise **non fournie**, sur le
texte entier. T1 est calculé (1) sur le texte original, FR ou EN, sans passer par une traduction, et
(2) **par morceaux** (phrases ou fenêtres de 128 mots), puis moyenné avec un poids = taille du morceau en mots,
comme le suggère le nom de la cible.

Variantes (2 × 2 × 2 = 8, toutes calculées) :
- découpage : `sent` (phrases, coupées sur . ! ? … et retours à la ligne, sans couper après les abréviations
  courantes « M. », « Mr. »…) ou `w128` (fenêtres consécutives de 128 mots) ;
- négation : `neg0` (aucune) ou `neg1` (dans les 3 mots qui suivent un mot de négation, sans franchir une
  fin de phrase, la valence est retournée autour du neutre : v → 1 − v ; l'arousal n'est pas modifié, la
  négation change le sens d'une émotion, pas son intensité ; les mots de négation eux-mêmes ne sont pas notés) ;
- parenthèses : `par1` (texte gardé tel quel) ou `par0` (texte entre ( ) ou [ ] retiré : en France ce sont
  surtout des didascalies « (Applaudissements sur les bancs du groupe…) » qui ne sont pas la parole de l'orateur).

Règles de calcul (choix simples et documentés, tous susceptibles d'être des variantes plus tard) :
- mots = suites de lettres (apostrophes internes gardées pour l'anglais : « don't ») ; minuscules ;
- français : élisions coupées (« l'espoir » → « espoir ») sauf si le mot entier est dans le lexique
  (« aujourd'hui ») ; repli morphologique minimal si le mot est absent : retrait du « s »/« x » final puis
  du « e » final (pluriels, féminins) ; anglais : repli « 's » et « s » final ;
- note d'un morceau = moyenne des notes des mots trouvés ; morceau sans mot trouvé = 0,5 (neutre, la même
  convention que les organisateurs pour les textes sans mot NRC) ; poids du morceau = nombre de mots ;
- texte sans aucun mot = 0,5.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import WORK

NRC_DIR = WORK / "external" / "nrc" / "v1" / "NRC-VAD-Lexicon"
NRC_V21 = WORK / "external" / "nrc" / "v21" / "NRC-VAD-Lexicon-v2.1"
FR_SOURCES = {"assemblee", "senat"}

NEGATORS = {
    "en": {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "without", "cannot", "nowhere",
           "hardly", "barely"},
    "fr": {"ne", "n", "pas", "jamais", "rien", "aucun", "aucune", "sans", "ni", "nullement", "guère", "personne"},
}
ABBREVIATIONS = {"m", "mm", "mme", "mmes", "mlle", "mr", "mrs", "ms", "dr", "st", "no", "nos", "vs", "etc", "art",
                 "cf", "p", "pp", "sen", "rep", "gen", "gov", "hon", "jr", "sr", "u.s", "e.g", "i.e"}
SCOPE = 3

# Jetons : mots (lettres + apostrophes internes) ou ponctuation de fin de phrase / saut de ligne.
TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*|[.!?…]+|\n")
PAREN_RE = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
VARIANTS = [(c, n, p) for c in ("sent", "w128") for n in (0, 1) for p in (1, 0)]


def variant_name(chunk: str, neg: int, par: int) -> str:
    return f"{chunk}_neg{neg}_par{par}"


@lru_cache(maxsize=1)
def load_lexicons() -> dict[str, dict[str, tuple[float, float]]]:
    """{'en': mot → (V, A), 'fr': mot → (V, A)}, notes v2.1 ramenées à [0,1] par (x + 1)/2.

    Seuls les termes d'un mot sont gardés (calcul mot à mot) : les expressions de plusieurs mots de la v2.1
    et les traductions françaises de plusieurs mots sont ignorées.
    """
    en = {}
    for line in (NRC_V21 / "NRC-VAD-Lexicon-v2.1.txt").read_text(encoding="utf-8").splitlines()[1:]:
        w, v, a, _ = line.split("\t")
        w = w.strip().lower()
        if w and " " not in w:
            en[w] = ((float(v) + 1) / 2, (float(a) + 1) / 2)
    acc: dict[str, list[tuple[float, float]]] = {}
    path = NRC_DIR / "OneFilePerLanguage" / "French-NRC-VAD-Lexicon.txt"
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        src, fr = parts[0].strip().lower(), parts[4].strip().lower().replace("’", "'")
        if not fr or " " in fr or src not in en:
            continue
        acc.setdefault(fr, []).append(en[src])
    fr_lex = {w: (float(np.mean([x[0] for x in vs])), float(np.mean([x[1] for x in vs]))) for w, vs in acc.items()}
    return {"en": en, "fr": fr_lex}


def _lookup(tok: str, lex: dict, lang: str):
    """Note (V, A) d'un mot, avec le repli morphologique minimal ; None si absent."""
    if tok in lex:
        return lex[tok]
    if lang == "fr":
        if "'" in tok:                       # élision : l'espoir → espoir, qu'il → il
            tail = tok.rsplit("'", 1)[1]
            if tail in lex:
                return lex[tail]
            tok = tail
        for cand in ((tok[:-1],) if tok.endswith(("s", "x")) else ()) + \
                    ((tok[:-1],) if tok.endswith("e") else ()) + \
                    ((tok[:-2],) if tok.endswith("es") else ()):
            if cand in lex:
                return lex[cand]
    else:
        if tok.endswith("'s") and tok[:-2] in lex:
            return lex[tok[:-2]]
        if tok.endswith("s") and tok[:-1] in lex:
            return lex[tok[:-1]]
    return None


def _tokens(text: str):
    """Liste de (mot ou None pour une frontière de phrase)."""
    out = []
    prev = None
    for m in TOKEN_RE.finditer(text):
        t = m.group(0)
        if t == "\n" or t[0] in ".!?…":
            # un point juste après une abréviation (« M. », « Mr. ») n'est pas une fin de phrase
            if t == "." and prev is not None and prev in ABBREVIATIONS:
                continue
            out.append(None)
            prev = None
        else:
            t = t.lower().replace("’", "'")
            out.append(t)
            prev = t
    return out


def _chunks(toks, mode: str):
    """Découpe une liste de jetons en morceaux (listes de mots), selon `sent` ou `w128`."""
    if mode == "sent":
        cur, res = [], []
        for t in toks:
            if t is None:
                if cur:
                    res.append(cur); cur = []
            else:
                cur.append(t)
        if cur:
            res.append(cur)
        return res
    words = [t for t in toks if t is not None]
    return [words[i:i + 128] for i in range(0, len(words), 128)]


def _negated_flags(toks, lang: str) -> list[bool]:
    """Pour chaque jeton, True s'il est dans la portée (SCOPE mots) d'une négation, sans franchir une frontière."""
    neg = NEGATORS[lang]
    flags, left = [], 0
    for t in toks:
        if t is None:
            left = 0
            flags.append(False)
            continue
        is_neg = t in neg or t.endswith("n't")
        flags.append(left > 0 and not is_neg)
        if is_neg:
            left = SCOPE
        elif left > 0:
            left -= 1
    return flags


def score_text(text: str, source: str) -> dict[str, float]:
    """Les 8 variantes × (V, A) pour un texte, plus quelques diagnostics (couverture)."""
    lang = "fr" if source in FR_SOURCES else "en"
    lex = load_lexicons()[lang]
    negs = NEGATORS[lang]
    out: dict[str, float] = {}
    for par in (1, 0):
        txt = text if par == 1 else PAREN_RE.sub(" ", text)
        toks = _tokens(txt)
        flags = _negated_flags(toks, lang)
        # note (V, A) et drapeau de négation de chaque mot ; les frontières restent None
        scored = []
        for t, f in zip(toks, flags):
            if t is None:
                scored.append(None)
            else:
                scored.append((t, _lookup(t, lex, lang), f))
        if par == 1:
            words = [s for s in scored if s is not None]
            out["n_words"] = float(len(words))
            out["coverage"] = float(np.mean([s[1] is not None for s in words])) if words else 0.0
        for mode in ("sent", "w128"):
            # on rebâtit les morceaux sur les triplets (mot, note, négation)
            chunks = _chunks(scored, mode)
            for neg in (0, 1):
                num_v = num_a = den = 0.0
                for ch in chunks:
                    vs, as_ = [], []
                    for t, va, f in ch:
                        if va is None:
                            continue
                        if neg and (t in negs or t.endswith("n't")):
                            continue                      # le mot de négation n'est pas noté
                        v, a = va
                        if neg and f:
                            v = 1.0 - v
                        vs.append(v); as_.append(a)
                    cv = sum(vs) / len(vs) if vs else 0.5
                    ca = sum(as_) / len(as_) if as_ else 0.5
                    w = len(ch)                           # poids = taille du morceau en mots
                    num_v += w * cv; num_a += w * ca; den += w
                name = variant_name(mode, neg, par)
                out[f"V_{name}"] = num_v / den if den else 0.5
                out[f"A_{name}"] = num_a / den if den else 0.5
    return out


def score_batch(args) -> list[dict[str, float]]:
    """Point d'entrée des processus fils (multiprocessing)."""
    texts, sources = args
    return [score_text(t, s) for t, s in zip(texts, sources)]


# =============================================================================================================
# Lexiques supplémentaires notés par des humains (étape 7, règles du 28/11 : aucun modèle pré-entraîné) :
#   T5 = normes de Warriner et al. (2013), anglais ; T6 = normes françaises natives FAN (2014) + Bonin (2018).
# Ces lexiques sont notés en une seule variante, la même que T1best : phrases, négation, sans parenthèses
# (`sent_neg1_par0`), pour que les professeurs ne diffèrent que par le lexique.
# =============================================================================================================
WARRINER_CSV = WORK / "external" / "warriner" / "BRM-emot-submit.csv"
FAN_XLSX = WORK / "external" / "fr_norms" / "FAN_Monnier_Syssau_2014.xlsx"
BONIN_XLSX = WORK / "external" / "fr_norms" / "Bonin_2018_norms.xlsx"


@lru_cache(maxsize=1)
def load_warriner() -> dict[str, tuple[float, float]]:
    """Warriner et al. (2013) : 13 915 lemmes anglais, V et A sur 1-9 ramenés à [0,1] par (x − 1)/8."""
    import pandas as pd

    d = pd.read_csv(WARRINER_CSV)
    d = d[d["Word"].astype(str).str.match(r"^[a-z]+(?:'[a-z]+)?$")]          # mots simples
    return {w: ((v - 1) / 8, (a - 1) / 8) for w, v, a in zip(d["Word"], d["V.Mean.Sum"], d["A.Mean.Sum"])}


@lru_cache(maxsize=1)
def load_fr_norms() -> tuple[dict[str, tuple[float, float]], dict]:
    """Normes françaises natives : FAN (1 031 mots, échelle 1-9) ∪ Bonin et al. 2018 (1 659 mots, échelle 1-5).

    Fusion : Bonin est ramené sur l'échelle de FAN par une régression linéaire ajustée sur les mots communs
    (558 mots ; r = 0,86 en valence mais seulement 0,28 en arousal : les deux études ne mesurent pas tout à fait
    la même « activation »), puis les deux notes sont moyennées quand un mot est dans les deux ; tout est ensuite
    ramené à [0,1] par (x − 1)/8. Renvoie (lexique, diagnostics de la fusion).
    """
    import pandas as pd

    fan = pd.read_excel(FAN_XLSX, header=None).iloc[3:, [0, 4, 6]]
    bon = pd.read_excel(BONIN_XLSX, header=None).iloc[2:, [0, 6, 8]]
    for d in (fan, bon):
        d.columns = ["w", "V", "A"]
        d["w"] = d["w"].astype(str).str.strip().str.lower().str.replace("’", "'")
        d[["V", "A"]] = d[["V", "A"]].astype(float)
    fan = fan[~fan["w"].str.contains(" ")].dropna().groupby("w").mean()
    bon = bon[~bon["w"].str.contains(" ")].dropna().groupby("w").mean()
    common = fan.index.intersection(bon.index)
    diag = {"n_fan": len(fan), "n_bonin": len(bon), "n_common": len(common)}
    mapped = bon.copy()
    for d in ("V", "A"):
        x, y = bon.loc[common, d].to_numpy(), fan.loc[common, d].to_numpy()
        slope, icpt = np.polyfit(x, y, 1)            # Bonin (1-5) → échelle FAN (1-9)
        mapped[d] = icpt + slope * bon[d]
        diag[f"r_{d}"] = float(np.corrcoef(x, y)[0, 1])
        diag[f"map_{d}"] = (float(icpt), float(slope))
    both = pd.concat([fan, mapped]).groupby(level=0).mean()
    both = ((both - 1) / 8).clip(0, 1)
    diag["n_words"] = len(both)
    return {w: (float(v), float(a)) for w, v, a in zip(both.index, both["V"], both["A"])}, diag


def _lookup_lemma_en(tok: str, lex: dict):
    """Repli morphologique pour un lexique de lemmes anglais (Warriner) : pluriels, -ed, -ing, -ly, -ies…"""
    if tok in lex:
        return lex[tok]
    cands = []
    if tok.endswith("'s"):
        cands.append(tok[:-2])
    if tok.endswith("ies"):
        cands.append(tok[:-3] + "y")
    if tok.endswith("es"):
        cands.append(tok[:-2])
    if tok.endswith("s"):
        cands.append(tok[:-1])
    if tok.endswith("ied"):
        cands.append(tok[:-3] + "y")
    if tok.endswith("ed"):
        cands += [tok[:-2], tok[:-1], tok[:-3] if len(tok) > 4 and tok[-3] == tok[-4] else ""]
    if tok.endswith("ing"):
        cands += [tok[:-3], tok[:-3] + "e", tok[:-4] if len(tok) > 5 and tok[-4] == tok[-5] else ""]
    if tok.endswith("ly"):
        cands.append(tok[:-2])
    for c in cands:
        if c and c in lex:
            return lex[c]
    return None


def score_text_single(text: str, lang: str, lex: dict, lemma_en: bool = False,
                      chunk: str = "sent", neg: int = 1, par: int = 0) -> tuple[float, float, float, int]:
    """Une seule variante (par défaut sent_neg1_par0) pour un lexique quelconque.

    Renvoie (V, A, couverture, nombre de mots notés). Différence avec score_text : un morceau sans aucun mot
    reconnu **n'entre pas** dans la moyenne (au lieu de valoir 0,5), et un texte sans aucun mot reconnu renvoie
    NaN : avec un petit lexique (≈ 2 500 mots en français), mettre 0,5 partout noierait le signal ; le professeur
    est alors « absent » pour ce texte, ce que l'analyse factorielle sait gérer.
    """
    txt = text if par == 1 else PAREN_RE.sub(" ", text)
    toks = _tokens(txt)
    flags = _negated_flags(toks, lang)
    negs = NEGATORS[lang]
    scored = [None if t is None else (t, (_lookup_lemma_en(t, lex) if lemma_en else _lookup(t, lex, lang)), f)
              for t, f in zip(toks, flags)]
    words = [s for s in scored if s is not None]
    n_found = sum(s[1] is not None for s in words)
    cov = n_found / len(words) if words else 0.0
    num_v = num_a = den = 0.0
    for ch in _chunks(scored, chunk):
        vs, as_ = [], []
        for t, va, f in ch:
            if va is None or (neg and (t in negs or t.endswith("n't"))):
                continue
            v, a = va
            vs.append(1.0 - v if (neg and f) else v)
            as_.append(a)
        if vs:
            w = len(ch)                                   # poids = taille du morceau en mots
            num_v += w * sum(vs) / len(vs); num_a += w * sum(as_) / len(as_); den += w
    if den == 0:
        return float("nan"), float("nan"), cov, n_found
    return num_v / den, num_a / den, cov, n_found


def score_batch_lex(args) -> list[tuple[float, float, float, int]]:
    """Processus fils : args = (textes, langues, nom du lexique ∈ {warriner, fr_norms})."""
    texts, langs, name = args
    if name == "warriner":
        lex, lemma = load_warriner(), True
    else:
        lex, lemma = load_fr_norms()[0], False
    return [score_text_single(t, l, lex, lemma_en=lemma) for t, l in zip(texts, langs)]
