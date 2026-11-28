"""Construit notebooks/hickathon7_pipeline.ipynb, le notebook de rendu, à partir du code de src/ (une seule source).

Usage : hackathon-hi/bin/python scripts/build_notebook.py [--execute]

- Section 2 : le code des modules de src/ est **recopié** tel quel, dans l'ordre des dépendances, en retirant
  les imports relatifs (`from .x import y`) et `from __future__` — tous les noms vivent dans le même espace du
  notebook. Le notebook n'importe donc jamais src/ : il est autonome. Toute correction se fait dans src/, puis
  on relance ce script.
- Sections 3 à 8 : données, professeurs, combinaison, élève, calage et soumission, contrôle du code.
  RETRAIN = False par défaut : on relit les résultats déjà calculés (work/candidates, work/teachers,
  work/models) ; RETRAIN = True relance les calculs (≈ 30-40 min, CPU ; Colab : Drive monté, voir Section 1).
- Aucun import de transformers ni de torch : aucun modèle pré-entraîné (règle du 28/11).
- --execute : exécute le notebook de bout en bout (équivalent de « Restart & Run All ») avec le noyau du venv
  et enregistre les sorties ; échoue à la première erreur.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "hickathon7_pipeline.ipynb"

# Ordre des dépendances (un module n'utilise que des noms définis plus haut).
MODULES = [
    ("config", "Chemins, constantes et faits attendus"),
    ("metrics", "Métriques (R² classique et corrélation²)"),
    ("data", "Lecture des données — classe DataLoader"),
    ("split", "Holdout du train, groupé par texte identique"),
    ("chunking", "Découpage simple en phrases / fenêtres de mots et moyenne pondérée par la taille"),
    ("lexicon", "Lexiques humains par morceaux : NRC VAD (T1), Warriner (T5), normes françaises (T6)"),
    ("candidates", "Registre des candidats (PROPRE / EXCLU)"),
    ("teachers", "Professeurs — classes Teacher, T0Teacher, T4Teacher, T1Teacher, T5Teacher, T6Teacher, T2CleanTeacher"),
    ("factor", "Combinaison sans étiquette — FactorCombiner, AnchoredFactorCombiner, EqualCombiner"),
    ("tabular", "Variables tabulaires de la tête (A, F, G) et vérification du schéma"),
    ("tfidf_student", "Élève PROPRE — classe TfidfStudent (TF-IDF + Ridge entraîné de zéro)"),
    ("char_cnn", "Petit réseau entraîné de zéro — classe CharCNNStudent (CNN de caractères ; torch importé à la demande)"),
    ("structural", "Candidats structurels S_fr, S_proc (aucun apprentissage)"),
    ("calibration", "Calage CCC sur le leaderboard (ȳ, τ, κ), mesure des candidats, mélange w* = Σ⁻¹κ ré-étiré"),
    ("submission", "Soumissions — classe SubmissionWriter"),
    ("final_predictor", "Calage final appliqué au contrôle (constantes ȳ, τ, poids, centrages ; repli élève seul)"),
    ("student_pipeline", "Contrôle du code — predict_file"),
]

REL_IMPORT = re.compile(r"^\s*from \.[\w.]* import .*$")
FUTURE = re.compile(r"^from __future__ import .*$")


def module_source(name: str) -> str:
    """Code du module sans imports relatifs ni `from __future__` (le reste est recopié à l'identique)."""
    lines = (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if not REL_IMPORT.match(ln) and not FUTURE.match(ln)]
    return f"# ===== recopié depuis src/{name}.py par scripts/build_notebook.py — ne pas éditer ici =====\n" + \
        "\n".join(kept).strip() + "\n"


INTRO = """# Hi!ckathon 7 — Valence et arousal des discours parlementaires

**Objectif.** Pour chaque discours du test (Assemblée nationale, Sénat, Chambre des communes, Congrès
américain), prédire deux notes dans [0,1] : `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean`.
Aucune note d'entraînement n'est fournie.

**Règles suivies** (organisateurs, 28/11) : *aucun modèle pré-entraîné* (ni XLM-R, ni LLM, ni embeddings ou
tokenizer pré-entraînés) — tout modèle est entraîné de zéro ; données externes annotées par des humains
autorisées et citées ; tout ce qui s'apprend se règle sur le **train** ; le test ne sert qu'à l'inférence.

**Méthode.**
1. *Professeurs* (notes fabriquées sans étiquette), calculés par morceaux (phrases) et moyennés avec un poids
   = taille du morceau, comme le suggère le nom de la cible :
   T0 colonnes NRC fournies ; T4 composante principale des variables NRC fournies ; T1best lexique NRC VAD
   v2.1 sur le texte original ; T5 normes de Warriner (anglais) ; T6 normes françaises natives FAN + Bonin ;
   T2_clean TF-IDF + Ridge appris de zéro sur EmoBank (anglais).
2. *Combinaison sans étiquette* (ajustée sur le train) : modèle à un facteur ancré sur T0, par langue,
   professeurs absents gérés ligne à ligne → pseudo-note **C_clean** ; variante à poids égaux C_eq_clean.
3. *Élève* : TF-IDF mots + caractères + 14 variables tabulaires (familles A, F, G ; jamais nrc_* ni ctx_*,
   masquées sur 20 % des exemples) → Ridge, entraîné de zéro sur le train ; seul modèle du contrôle du code.
4. *Calage pour le CCC de Lin* (métrique officielle) : (ȳ, τ, κ) déduits des scores des soumissions de
   calage ; chaque candidat est soumis calé (moyenne ȳ, écart-type τ) ; mélange final w* = Σ⁻¹κ ré-étiré à (ȳ, τ).

**Ressources externes** (à citer ; non redistribuées, absentes du rendu) : NRC VAD Lexicon v2.1 et v1
(Mohammad 2025, 2018 ; recherche non commerciale, redistribution interdite) ; Warriner, Kuperman & Brysbaert
(2013) ; Monnier & Syssau (2014, FAN) ; Bonin, Méot & Bugaiska (2018) ; EmoBank (Buechel & Hahn 2017,
CC-BY-SA 4.0).

**Exécution.** `RETRAIN = False` : relit les résultats enregistrés (quelques minutes, CPU suffit).
`RETRAIN = True` : recalcule tout depuis le parquet du train (≈ 30-40 min sur la VM ; sur Colab, monter Drive,
voir Section 1) ; `RESUME = True` saute les étapes dont le résultat est déjà sur le disque (reprise après une
coupure). Le journal détaillé (choix, commandes, durées, résultats) est dans `work/JOURNAL.md`."""

PARAMS = """# Section 1 — Configuration
import os, sys, random, time as _time
_T_START = _time.time()
RETRAIN = False          # True : tout recalculer depuis le parquet du train ; False : relire les résultats
RESUME = True            # avec RETRAIN : saute une étape dont le résultat existe déjà (reprise après coupure)
DEVICE = "auto"          # gardé pour l'interface du contrôle (--device auto) ; l'élève TF-IDF tourne sur CPU
SEED = 20261128
N_TRAIN_STUDENT = 0      # 0 = tout le train hors holdout (≈ 814 000 textes, ≈ 25 Go de RAM au pic, 36 min) ;
                         # Colab gratuit (~12 Go) : 300_000 ; test réduit : 50_000
CONTROL_INPUT = "sample_x_test.csv"      # n'importe quel CSV au format de x_test_final (chemin relatif à ROOT)
CONTROL_OUTPUT = "predictions.csv"
WORKERS = min(12, os.cpu_count() or 1)

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    # Colab : le projet vit sur Drive (work/train.parquet, work/test.parquet, work/external/, y_test_zero.csv…)
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ["HICK_ROOT"] = "/content/drive/MyDrive/hickathon7"
random.seed(SEED)
import numpy as np
np.random.seed(SEED)
print(f"Colab : {IN_COLAB} ; RETRAIN = {RETRAIN} ; {WORKERS} processus")"""

SECTIONS = [
    ("md", "## Section 3 — Données\nConversion CSV → parquet float32 (une fois), puis lecture par colonnes "
           "(sur Colab, seuls les parquet sont copiés sur Drive)."),
    ("code", """loader = DataLoader()
if RETRAIN and not PQ_TRAIN.exists():
    print(loader.convert())
test_meta = loader.test(["id", "source"])
train_meta = loader.train(["id", "source"])
print(f"train : {len(train_meta):,} lignes, test : {len(test_meta):,} lignes")
print(pd.concat({"train": train_meta.source.value_counts(), "test": test_meta.source.value_counts()}, axis=1))
assert len(train_meta) == EXPECTED["train"]["n"] and len(test_meta) == EXPECTED["test"]["n"]"""),
    ("md", "## Section 4 — Professeurs\nCalculs fixes (lexiques) ou modèles appris sur des données externes "
           "(T4 : ACP ajustée sur le train ; T2_clean : EmoBank) — appliqués au train et au test. Avec "
           "`RETRAIN`, chaque professeur est recalculé et enregistré dans `work/teachers/` (≈ 8 min au total)."),
    ("code", """TEACHER_NAMES = ["T0", "T4", "T1best", "T5", "T6", "T2_clean"]
cols_T4 = sorted({c for spec in T4_SPEC.values() for c in spec} | set(T0_COL.values()))
t4 = T4Teacher()
if RETRAIN and not (RESUME and (ARTIFACTS / "t4_pca_V.json").exists()):
    t4.fit(loader.train(["id"] + cols_T4))
t2c = T2CleanTeacher()
if RETRAIN and not (RESUME and t2c.path.exists()):
    print(t2c.fit(WORK / "external" / "emobank" / "emobank.csv"))
print("T2_clean, R² sur le test EmoBank :", {k: round(v, 3) for k, v in t2c.load().report.items() if k.startswith("test_r2")})


def teacher_table(split):
    \"\"\"Une ligne par texte : id, source, lang, {V,A}_{professeur} (recalculés si RETRAIN, sinon relus).\"\"\"
    df = loader.get(split, ["id", "source", "clean_text"] + cols_T4)
    out = df[["id", "source"]].copy()
    out["lang"] = language(out["source"])
    t1_path = TEACHERS / f"{split}_T1.parquet"
    if RETRAIN and not (RESUME and t1_path.exists()):
        T1Teacher(workers=WORKERS).score_all(df).to_parquet(t1_path, index=False)
    t1 = pd.read_parquet(t1_path, columns=["V_sent_neg1_par0", "A_sent_neg1_par0"])
    frames = {"T0": T0Teacher().score(df), "T4": t4.score(df),
              "T1best": pd.DataFrame({"V": t1["V_sent_neg1_par0"], "A": t1["A_sent_neg1_par0"]})}
    for name, tch in (("T5", T5Teacher(WORKERS)), ("T6", T6Teacher(WORKERS)), ("T2_clean", t2c)):
        path = TEACHERS / f"{split}_{name}.parquet"
        if RETRAIN and not (RESUME and path.exists()):
            tch.score(df).to_parquet(path, index=False)        # sauvegarde après chaque professeur (reprise)
        frames[name] = pd.read_parquet(path)
    for name, f in frames.items():
        out[f"V_{name}"], out[f"A_{name}"] = f["V"].to_numpy(np.float64), f["A"].to_numpy(np.float64)
    return out


tt = {split: teacher_table(split) for split in ("train", "test")}
if RETRAIN:   # candidats simples (familles 1 et 2) : nécessaires au calage et aux soumissions
    for name, fam in (("T0", 1), ("T4", 1), ("T1best", 2)):
        register(name, fam, "voir JOURNAL.md", "NRC VAD v2.1" if name == "T1best" else "aucune", 0,
                 *[pd.DataFrame({"id": tt[s_]["id"], "V": tt[s_][f"V_{name}"], "A": tt[s_][f"A_{name}"]})
                   for s_ in ("train", "test")])
rows = []
for split, df in tt.items():
    for src in sorted(df.source.unique()):
        sub = df[df.source == src]
        for name in TEACHER_NAMES[1:]:
            for d in "VA":
                x = sub[f"{d}_{name}"]
                ok = x.notna()
                if ok.sum() > 100:
                    rows.append({"split": split, "chambre": src, "professeur": name, "dim": d, "présent": ok.mean(),
                                 "r_T0": np.corrcoef(x[ok], sub.loc[ok, f"{d}_T0"])[0, 1]})
summary = pd.DataFrame(rows)
print("Corrélation avec T0 par chambre (train / test) :")
print(summary.pivot_table(index=["chambre", "professeur"], columns=["dim", "split"], values="r_T0").round(3))"""),
    ("code", """import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, d in zip(axes, "VA"):
    piv = summary[(summary.split == "test") & (summary.dim == d)].pivot(index="chambre", columns="professeur", values="r_T0")
    piv.plot.bar(ax=ax, rot=0)
    ax.set_title(f"{d} : corrélation de chaque professeur avec T0 (test)")
    ax.axhline(0, color="k", lw=0.5)
plt.tight_layout(); plt.show()"""),
    ("md", "## Section 5 — Combinaison sans étiquette (ajustée sur le train)\nModèle à un facteur ancré sur T0, "
           "par langue : anglais {T0, T5, T2_clean} (juste identifié), français {T0, T6} (identifié en supposant "
           "la même variance d'erreur de T0 dans les deux langues, T0 étant calculé de la même façon partout). "
           "Un professeur absent sort du score ligne à ligne. On vérifie que la combinaison recalculée ici "
           "reproduit la pseudo-note enregistrée, puis on contrôle le test **sans rien réajuster**."),
    ("code", """tr, te = tt["train"], tt["test"]
comb = AnchoredFactorCombiner("T0").fit(tr, tr["lang"].to_numpy())
eq = EqualCombiner("T0").fit(tr, tr["lang"].to_numpy())
for d in "VA":
    for g in ("en", "fr"):
        p = comb.params[d][g]
        print(f"{d}/{g} : " + "  ".join(f"{n}: ρ² {q:.2f} part {w:.2f}" for n, q, w in
              zip(p["teachers"], p["rho2"], p["weights_norm"])) + f"  | ρ²(combinaison) {p['composite_rho2']:.2f}")
C = {s: comb.transform(df, df["lang"].to_numpy()) for s, df in tt.items()}
E = {s: eq.transform(df, df["lang"].to_numpy()) for s, df in tt.items()}
if RETRAIN:
    (ARTIFACTS / "c_clean.json").write_text(json.dumps(comb.as_dict(), indent=1))
    (ARTIFACTS / "c_eq_clean.json").write_text(json.dumps(eq.as_dict(), indent=1))
    for name, X in (("C_clean", C), ("C_eq_clean", E)):
        register(name, 3, "voir JOURNAL.md, étape 8", "NRC, Warriner, FAN, Bonin, EmoBank", 0,
                 pd.DataFrame({"id": tr["id"], "V": X["train"]["V"], "A": X["train"]["A"]}),
                 pd.DataFrame({"id": te["id"], "V": X["test"]["V"], "A": X["test"]["A"]}))
saved = load_candidate("C_clean", "test")
for d in "VA":
    print(f"C_clean-{d} : écart max avec la pseudo-note enregistrée = {np.abs(C['test'][d] - saved[d].to_numpy()).max():.2e}")
chk = []
for s, df in tt.items():
    for src in sorted(df.source.unique()):
        m = (df.source == src).to_numpy()
        for d in "VA":
            chk.append({"split": s, "chambre": src, "dim": d, "C_clean moy": C[s][d][m].mean(), "C_clean σ": C[s][d][m].std(),
                        "r(C_clean, T0)": np.corrcoef(C[s][d][m], df.loc[m, f"{d}_T0"])[0, 1],
                        "r(C_clean, C_eq_clean)": np.corrcoef(C[s][d][m], E[s][d][m])[0, 1]})
print(pd.DataFrame(chk).pivot_table(index=["chambre", "dim"], columns="split").round(3))"""),
    ("code", """fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for i, d in enumerate("VA"):
    for j, src in enumerate(sorted(tr.source.unique())):
        ax = axes[i, j]
        for s, df in tt.items():
            ax.hist(C[s][d][(df.source == src).to_numpy()], bins=60, density=True, histtype="step", label=s)
        ax.set_title(f"C_clean {d} — {src}", fontsize=9)
axes[0, 0].legend(); plt.tight_layout(); plt.show()"""),
    ("md", "## Section 6 — Élève PROPRE (entraîné de zéro sur le train)\nTF-IDF mots 1-2 + caractères 2-5 + 14 "
           "variables tabulaires (A, F, G) masquées sur 20 % des exemples → Ridge, sur C_clean. Holdout : 5 % des "
           "textes distincts du train (le test ne partage aucun texte avec le train : le holdout l'imite). "
           "`RETRAIN` réentraîne (≈ 36 min et ≈ 25 Go de RAM sur tout le train ; réduire `N_TRAIN_STUDENT` sur Colab)."),
    ("code", """student_dir = STUDENT_DIR
allowed = TabularFeatures.allowed_columns(ROOT / "Features_dictionary_EN_FR.xlsx", loader.features())
if RETRAIN and not (RESUME and (student_dir / STUDENT_FILE).exists()):
    train = loader.train(["id", "clean_text", "source"] + allowed)
    y = load_candidate("C_clean", "train")
    train[["V", "A"]] = y[["V", "A"]].to_numpy()
    is_ho = train["id"].isin(holdout_ids(train["id"].to_numpy(), train["clean_text"].to_numpy())).to_numpy()
    reservoir = train.loc[~is_ho, "id"].to_numpy()
    tr_ids = reservoir if N_TRAIN_STUDENT == 0 else train_sample(reservoir, N_TRAIN_STUDENT)
    trs = train[train["id"].isin(tr_ids)].reset_index(drop=True)
    sel = train[train["id"].isin(train_sample(reservoir, 100_000))]
    tab = TabularFeatures().select(sel, sel[["V", "A"]], allowed).fit(trs)
    st = TfidfStudent()
    print(st.fit(trs, trs[["V", "A"]], tab, mask_prob=0.2, teacher="C_clean"))
    st.save(student_dir / STUDENT_FILE)
    p_tr, _ = st.predict_df(train, workers=WORKERS, log=lambda m: None)
    test_full = loader.test(["id", "clean_text", "source"] + tab.columns)
    p_te, _ = st.predict_df(test_full, workers=WORKERS, log=lambda m: None)
    register("tfidf_Cclean", 4, "TF-IDF + Ridge sur C_clean (notebook)", "aucune à l'inférence", 0, p_tr, p_te)
    ho = train[is_ho].reset_index(drop=True)
    p_ho, _ = st.predict_df(ho, workers=WORKERS, log=lambda m: None)
    r_ho = report(ho[["V", "A"]], p_ho[["V", "A"]], ho["source"].to_numpy())
    rep_path_new = student_dir / "train_report.json"
    rep_path_new.write_text(json.dumps({"holdout_avec_variables": r_ho.assign(base="lignes").to_dict(orient="records"),
                                        "holdout_texte_seul": r_ho.assign(base="lignes").to_dict(orient="records"),
                                        "note": "rapport réduit du notebook (texte seul non recalculé)"}, default=float))
    del train, trs, test_full
student = load_student(student_dir)
print(f"élève : professeur {student.meta['teacher']}, {student.meta['train']['n_texts']:,} textes, "
      f"{student.meta['train']['n_features']:,} variables ; tête tabulaire : {student.tab.columns}")
rep_path = student_dir / "train_report.json"
if rep_path.exists():
    rep = json.loads(rep_path.read_text())
    for regime in ("avec_variables", "texte_seul"):
        r = pd.DataFrame(rep[f"holdout_{regime}"])
        print(f"R² holdout ({regime}) :")
        print(r.pivot_table(index="source", columns=["base", "dim"], values="r2_sse").round(3))"""),
    ("md", "## Section 7 — Calage CCC et soumission\nMétrique : CCC de Lin. Pour p = m + λ·u, CCC = 2λκ/(τ² + λ²ν "
           "+ (ȳ − m)²), maximal en m = ȳ, λ = τ/√ν où il vaut ρ = corr(y, u). Les soumissions sub01 (T0), sub02 "
           "(T̄0 + 2,5·(T0 − T̄0)) et sub03 (T0 + 0,10) donnent (ȳ, τ, κ) par un système linéaire (statistiques "
           "exactes des fichiers, bornage compris) ; chaque candidat soumis calé donne son κ_j ; mélange w* = Σ⁻¹κ "
           "ré-étiré à (ȳ, τ). Démonstration sur une cible **synthétique** (scores arrondis à 2 décimales), puis "
           "vérification du format des soumissions préparées."),
    ("code", """FILES = ["sub01_T0_raw", "sub02_T0_stretch2.5", "sub03_T0_plus0.10"]
_mk = {"sub01_T0_raw": lambda x: x, "sub02_T0_stretch2.5": lambda x: x.mean() + 2.5 * (x - x.mean()),
       "sub03_T0_plus0.10": lambda x: x + 0.10}
ref = load_candidate("T0", "test")
for n, f in _mk.items():                      # recréées si absentes (Drive neuf)
    if not (SUBMISSIONS / f"{n}.csv").exists():
        write_submission(ref["id"].to_numpy(), f(ref["V"].to_numpy()), f(ref["A"].to_numpy()), SUBMISSIONS / f"{n}.csv")
        print(f"soumission recréée : {n}")
subs = [pd.read_csv(SUBMISSIONS / f"{n}.csv") for n in FILES]
rng = np.random.default_rng(0)
cen = lambda x: x - x.mean()                  # noqa: E731
U = {n: cen(load_candidate(n, "test")["V"].to_numpy(np.float64)) for n in ["T0", "tfidf_Cclean", "T56", "S_proc"]}
y_demo = np.clip(0.55 + 0.9 * U["tfidf_Cclean"] + 0.4 * U["T56"] + rng.normal(0, 0.07, len(U["T0"])), 0, 1)  # SYNTHÉTIQUE
C = [round(ccc(y_demo, s[TARGETS[0]].to_numpy()), 2) for s in subs]
stats = [SubStats.of(s[TARGETS[0]].to_numpy(), U["T0"]) for s in subs]
mo = solve_exact(C, stats, float(U["T0"].var()))
mc = monte_carlo(C, stats, float(U["T0"].var()), 2, n=2000)
print(f"démo : CCC {C} → ȳ {mo.ybar:.4f} (vrai {y_demo.mean():.4f}), τ {mo.tau:.4f} (vrai {y_demo.std():.4f}), "
      f"ρ_T0 {mo.rho:.3f} (vrai {np.corrcoef(y_demo, U['T0'])[0, 1]:.3f}) ; IC 95 % ȳ {np.round(mc['ybar'][::2], 4)}")
names = list(U)
kap = []
for n in names:                                # chaque candidat « soumis calé » → son score → κ_j
    p = np.clip(calibrated(U[n], mo.ybar, mo.tau), 0, 1)
    kap.append(measure_candidate(round(ccc(y_demo, p), 2), SubStats.of(p, U[n]), mo)["kappa"])
Um = np.column_stack([U[n] for n in names])
bl = blend_weights(Um, kap, mo.tau)
pb = np.clip(blend_predict(Um, bl["weights"], mo.ybar, mo.tau), 0, 1)
print("démo mélange : poids", dict(zip(names, np.round(bl["weights"], 3))), f"; CCC attendu {bl['ccc_expected']:.3f}, "
      f"réel {ccc(y_demo, pb):.3f} ; meilleur seul {max(np.corrcoef(y_demo, U[n])[0, 1] for n in names):.3f}")
if (ARTIFACTS / "calibration.json").exists():
    print("calage réel :", {d: json.loads((ARTIFACTS / "calibration.json").read_text())[d]["exact"] for d in "VA"})
writer = SubmissionWriter()
for p in sorted(SUBMISSIONS.glob("*.csv")):
    problems = writer.check(p)
    print(f"[{'OK' if not problems else 'INVALIDE'}] {p.name}" + (f" — {problems}" if problems else ""))"""),
    ("md", "## Section 8 — Contrôle du code\nPrétraitement + inférence de l'élève sur le fichier `CONTROL_INPUT` "
           "(10 000 lignes ; même fonction que `predict.py`), temps affiché. Puis le même fichier **sans les "
           "variables fournies ni id ni source** : le mode texte seul doit prendre le relais."),
    ("code", """t = _time.time()
res = predict_file(ROOT / CONTROL_INPUT, ROOT / CONTROL_OUTPUT, DEVICE)
print(f"contrôle : {res['rows']:,} lignes en {_time.time() - t:.1f} s sur {res['device']}")
pred = pd.read_csv(ROOT / CONTROL_OUTPUT)
assert pred[TARGETS].notna().all().all() and pred[TARGETS].min().min() >= 0 and pred[TARGETS].max().max() <= 1
print(pred.describe().T[["mean", "std", "min", "max"]].round(4))
raw_ctrl = pd.read_csv(ROOT / CONTROL_INPUT, usecols=["clean_text"])
tmp_in, tmp_out = WORK / "logs" / "control_text_only.csv", WORK / "logs" / "control_text_only_pred.csv"
raw_ctrl.to_csv(tmp_in, index=False)
res2 = predict_file(tmp_in, tmp_out, DEVICE)
p2 = pd.read_csv(tmp_out)
print(f"texte seul : {len(p2):,} lignes, avertissements : {res2['schema_warnings']}, colonnes manquantes : "
      f"{len(res2['missing_columns'])}")
for d, t_ in zip("VA", TARGETS):
    print(f"corrélation texte seul / avec variables ({d}) : {np.corrcoef(pred[t_], p2[t_])[0, 1]:.3f}")
print(f"notebook complet en {_time.time() - _T_START:.0f} s")"""),
]


def build() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "hackathon-hi", "display_name": "hackathon-hi", "language": "python"}
    cells = [new_markdown_cell(INTRO), new_code_cell(PARAMS),
             new_markdown_cell("## Section 2 — Classes et fonctions\nCode recopié depuis `src/` (une seule source ; "
                               "régénéré par `scripts/build_notebook.py`). Bibliothèques : numpy, pandas, pyarrow, "
                               "scikit-learn, scipy, matplotlib, openpyxl, joblib — **aucun modèle pré-entraîné**.")]
    cells.append(new_code_cell("import os, json, re, time, math\nimport numpy as np\nimport pandas as pd\n"
                               "from pathlib import Path\n"
                               "from dataclasses import dataclass, asdict, field"))
    for name, title in MODULES:
        cells.append(new_markdown_cell(f"### 2.{MODULES.index((name, title)) + 1} {title} — `src/{name}.py`"))
        cells.append(new_code_cell(module_source(name)))
    for kind, text in SECTIONS:
        cells.append(new_markdown_cell(text) if kind == "md" else new_code_cell(text))
    nb.cells = cells
    return nb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--retrain", action="store_true", help="exécution avec RETRAIN = True (simulation de Colab)")
    ap.add_argument("--root", default=None, help="HICK_ROOT pour l'exécution (dossier isolé)")
    ap.add_argument("--n-train", type=int, default=None, help="N_TRAIN_STUDENT pour l'exécution")
    ap.add_argument("--out", default=None, help="notebook exécuté écrit ailleurs (le notebook de rendu reste intact)")
    args = ap.parse_args()
    OUT.parent.mkdir(exist_ok=True)
    nb = build()
    out = Path(args.out) if args.out else OUT
    if args.retrain or args.root or args.n_train is not None:
        # simulation : on modifie seulement la cellule de configuration de la copie exécutée
        cfg = nb.cells[1]
        if args.retrain:
            cfg.source = cfg.source.replace("RETRAIN = False ", "RETRAIN = True  ")
        if args.n_train is not None:
            cfg.source = cfg.source.replace("N_TRAIN_STUDENT = 0 ", f"N_TRAIN_STUDENT = {args.n_train} ")
        if args.root:
            cfg.source = cfg.source.replace("IN_COLAB = ", f"os.environ['HICK_ROOT'] = {args.root!r}\nIN_COLAB = ", 1)
    else:
        nbformat.write(nb, OUT)
    print(f"notebook écrit : {out} ({len(nb.cells)} cellules)")
    if args.execute:
        from nbclient import NotebookClient

        t = time.time()
        client = NotebookClient(nb, timeout=3600, kernel_name="hackathon-hi",
                                resources={"metadata": {"path": str(OUT.parent)}})
        try:
            client.execute()
        finally:
            nbformat.write(nb, out)
        print(f"exécuté sans erreur en {time.time() - t:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
