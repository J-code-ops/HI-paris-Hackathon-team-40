# Hi!ckathon 7 — Valence et arousal des discours parlementaires

## Objectif
Prédire, pour chaque discours du jeu de test (Assemblée nationale, Sénat, Chambre des communes, Congrès américain),
deux notes dans [0,1] : `valence_chunks_weighted_mean` et `arousal_chunks_weighted_mean`.
Aucune note d'entraînement n'est fournie : le projet fabrique des pseudo-notes à partir de « professeurs »
(lexiques notés par des humains appliqués par morceaux, modèle appris de zéro sur EmoBank, composantes des
variables fournies), les combine par analyse factorielle, puis les distille dans un élève **entraîné de zéro**
(TF-IDF + Ridge, et un petit CNN de caractères), seul modèle utilisé au contrôle du code.

**Règles (organisateurs, 28/11)** : aucun modèle pré-entraîné (ni XLM-R, ni LLM, ni embeddings ou tokenizer
pré-entraînés) ; données externes annotées par des humains autorisées et citées ; tout ce qui s'apprend se
règle sur le **train** ; le test ne sert qu'à l'inférence. Le travail antérieur fondé sur XLM-R et Qwen est
conservé pour l'historique dans `archive/excluded_pretrained/` et marqué EXCLU (voir
[work/JOURNAL.md](work/JOURNAL.md), partie I) ; il ne fait pas partie du rendu.

Détail de chaque étape (choix, commandes, durées, résultats) : [work/JOURNAL.md](work/JOURNAL.md) ;
résumé des benchmarks : [work/benchmarks.md](work/benchmarks.md) ; candidats : [work/candidates/REGISTRY.md](work/candidates/REGISTRY.md).

## Installation
Le venv `hackathon-hi/` existe déjà ; toujours utiliser son interpréteur (ne pas créer d'autre venv).
Dépendances exactes : [requirements.txt](requirements.txt) (numpy, pandas, pyarrow, scipy, scikit-learn,
joblib, openpyxl, matplotlib ; lightgbm et fairlearn pour le site ; torch seulement pour le CNN de caractères).
```bash
cd /home/tuxae/alice/test
PY=hackathon-hi/bin/python
```
Les CSV bruts doivent se trouver à la racine du projet.

**Ressources externes** (à retélécharger, jamais redistribuées — `work/external/` est exclu par `.gitignore`) :
| dossier | ressource | source | licence |
|---|---|---|---|
| `work/external/nrc/` | NRC VAD Lexicon v2.1 (+ v1 pour la traduction française) | https://saifmohammad.com/WebPages/nrc-vad.html | recherche non commerciale, redistribution interdite |
| `work/external/warriner/` | Warriner, Kuperman & Brysbaert (2013) | Springer, ESM 1 de doi:10.3758/s13428-012-0314-x | recherche, citation |
| `work/external/fr_norms/` | FAN (Monnier & Syssau 2014) ; Bonin, Méot & Bugaiska (2018) | Springer, ESM de doi:10.3758/s13428-013-0431-1 et doi:10.3758/s13428-018-1014-y | recherche, citation |
| `work/external/emobank/` | EmoBank (Buechel & Hahn 2017) | https://github.com/JULIELab/EmoBank | CC-BY-SA 4.0 |

## Structure
```
.
├── CLAUDE.md                     # contexte complet et règles du projet
├── README.md, requirements.txt
├── predict.py                    # contrôle du code : CSV brut → prédictions (élève seul)
├── .gitignore                    # work/external/ (lexiques) et les données ne sont jamais publiés
├── notebooks/hickathon7_pipeline.ipynb   # notebook de rendu autonome (généré par scripts/build_notebook.py)
├── src/
│   ├── config.py                 # chemins (HICK_ROOT pour Colab/Drive), constantes, faits attendus
│   ├── data.py                   # CSV → parquet (pyarrow en flux), chargement — DataLoader
│   ├── split.py                  # holdout : 5 % des textes distincts du TRAIN, groupés par texte identique
│   ├── metrics.py                # R² (1−SSE/SST et corrélation²) global et par chambre
│   ├── chunking.py               # phrases / fenêtres de mots (regex) + moyenne pondérée par la taille
│   ├── lexicon.py                # NRC VAD v2.1 par morceaux (T1), Warriner (T5), normes FR FAN + Bonin (T6)
│   ├── teachers.py               # T0, T4 (ACP orientée), T1best, T5, T6, T2_clean (TF-IDF + Ridge sur EmoBank)
│   ├── factor.py                 # modèle à un facteur : AnchoredFactorCombiner (C_clean), EqualCombiner (C_eq_clean)
│   ├── candidates.py             # registre des candidats (statut PROPRE / EXCLU)
│   ├── tabular.py                # 14 variables A/F/G de la tête, masquage, check_schema (robustesse)
│   ├── tfidf_student.py          # élève TF-IDF mots + caractères + variables → Ridge (CPU)
│   ├── char_cnn.py               # élève CNN de caractères entraîné de zéro (GPU ou CPU)
│   ├── calibration.py            # Calibrator : (ȳ, τ², κ) depuis les scores, p = m + λ·u, mélange w* = Σ⁻¹κ
│   ├── submission.py             # écriture alignée sur y_test_zero.csv + validation du format
│   ├── student_pipeline.py       # predict_file : CSV brut → schéma → élève → CSV
│   ├── site_features.py          # site : variables interprétables (didascalies, thèmes, dates, forme du texte)
│   ├── xai_text.py               # site : substitut textuel, coefficients, contributions exactes, LIME, CheckList
│   └── xai_fairness.py           # site : équité à la Fairlearn (parité démographique), test d'inversion du genre
├── scripts/
│   ├── 01_convert_parquet.py     # étape 1 : CSV → parquet
│   ├── 02_teachers_t0_t4.py      # étape 2 : T0, T4, sub01, sub02
│   ├── 03a_tfidf_ridge.py        # étape 3a : benchmark TF-IDF (historique)
│   ├── 04a_t1_nrc_chunks.py      # T1 : NRC par morceaux, 8 variantes
│   ├── 07_clean_teachers.py      # T5, T6, T2_clean + couverture et corrélations par chambre
│   ├── 08_combine_clean.py       # C_clean, C_eq_clean (ajustés sur le train) + contrôles sur le test
│   ├── 09_tfidf_student.py       # élève tfidf_Cclean (+ temps sur 10 000 lignes)
│   ├── 10_charcnn_student.py     # élève cnn_Cclean
│   ├── make_submission.py        # --V cand --A cand [--m_ --lambda_ --delta_] + vérification
│   ├── calibrate.py              # scores sub01/02/03 → ȳ, τ², κ ; commande de sub04
│   ├── blend.py                  # mélange final w* = Σ⁻¹κ à partir des scores des candidats
│   ├── test_calibrate.py         # validation du calage sur cible synthétique
│   ├── check_submission.py       # vérification du format d'une soumission
│   ├── build_notebook.py         # génère / exécute le notebook de rendu
│   ├── make_rendu.py             # dossier de rendu pour HFactory (notebook + élèves + code), taille
│   ├── build_site_data.py        # site : prédictions → site/data/site_data.json (SHAP, LIME, équité, robustesse)
│   └── build_site.py             # site : insère le JSON dans site/template.html → site/data/index.html
├── site/
│   ├── template.html             # site « Parliament Pulse » (une seule page, sans dépendance externe)
│   └── data/                     # sorties générées (JSON, index.html) : exclues par .gitignore
├── archive/excluded_pretrained/  # code EXCLU (XLM-R, Qwen) — historique seulement
└── work/                         # artefacts générés
    ├── JOURNAL.md, benchmarks.md
    ├── train.parquet, test.parquet
    ├── artifacts/                # t4_pca_{V,A}.json, t2_clean.joblib, c_clean.json, c_eq_clean.json, holdout_train_ids.npy
    ├── external/                 # lexiques et corpus externes (NE PAS REDISTRIBUER)
    ├── teachers/                 # {train,test}_{T0,T1,T4,T5,T6,T2_clean}.parquet + rapports
    ├── models/                   # student_tfidf/ (élève du contrôle), student_cnn/
    ├── candidates/               # <nom>__{train,test}.parquet + REGISTRY.md
    ├── submissions/              # sub01, sub02 (déposées), sub03a (corr², C_clean), sub03b (R², T0 + 0,05)
    │   └── EXCLU_NE_PAS_DEPOSER/ # ancienne sub03a (C1, pré-entraîné)
    └── logs/
```

## Tout relancer (VM)
```bash
PY=hackathon-hi/bin/python
$PY scripts/01_convert_parquet.py | tee work/logs/01_convert.log                 # ≈ 25 s
$PY scripts/02_teachers_t0_t4.py | tee work/logs/02_teachers.log                 # ≈ 5 s (T0, T4, sub01, sub02)
$PY scripts/04a_t1_nrc_chunks.py --workers 12 | tee work/logs/04a_t1_nrc_chunks.log   # ≈ 1 min
$PY scripts/07_clean_teachers.py | tee work/logs/07_clean_teachers.log          # ≈ 7 min (T5, T6, T2_clean)
$PY scripts/08_combine_clean.py | tee work/logs/08_combine_clean.log            # ≈ 11 min (dont contrôles sklearn)
tmux new -d -s s9  "$PY scripts/09_tfidf_student.py --teacher C_clean 2>&1 | tee work/logs/09_tfidf_full.log"
tmux new -d -s s10 "$PY scripts/10_charcnn_student.py --teacher C_clean 2>&1 | tee work/logs/10_cnn_full.log"
$PY scripts/make_submission.py --V C_clean --A C_clean --name sub03a_corr2__C_clean
$PY scripts/make_submission.py --V T0 --A T0 --delta_V 0.05 --delta_A 0.05 --name sub03b_R2__T0_plus0.05
$PY scripts/calibrate.py --sub01 RV RA --sub02 RV RA --sub03 RV RA       # après lecture des leaderboards
$PY scripts/blend.py --target V --scored C_clean:R1 tfidf_Cclean:R2 ...  # mélange final (par cible)
$PY scripts/build_notebook.py --execute                                  # « Restart & Run All »
$PY scripts/make_rendu.py                                                # dossier rendu/ + taille
```
Règle : tout calcul de plus de 10 minutes se lance dans tmux avec un log dans `work/logs/`.
Le holdout et les objets appris (ACP, combinaisons, T2_clean) sont créés au premier lancement puis seulement
relus ; pour les refaire, supprimer le fichier correspondant dans `work/artifacts/`.

## Site « Parliament Pulse » (piste 3 : émotionnalité robuste et explicable)
Page unique qui explique le modèle soumis : où se situe chaque chambre, ce que le modèle a appris (explications
**globales**), pourquoi un discours reçoit sa note (explications **locales**), robustesse et équité.

| partie | méthodes | code |
|---|---|---|
| A. global | substitut LightGBM ajusté sur le **train** + TreeSHAP (familles, nuage, dépendances, interactions par chambre), décomposition des évolutions par période, coefficients du substitut textuel (méthode 1 du cours) | `build_site_data.py`, `xai_text.global_coefficients` |
| B. local | contributions exactes c = w·x (méthode 2), LIME (méthode 3), occlusion, cascade SHAP, word shifts entre périodes | `xai_text.py` |
| C. robustesse | fidélité des substituts (holdout groupé), stabilité du classement des familles, accord LIME / exact et compréhensivité (ERASER), tests CheckList, tendance sans didascalies ni interjections, indépendance à la longueur | `build_site_data.py`, `xai_text.py` |
| D. équité | parité démographique (Fairlearn `MetricFrame`, écart et ratio, IC bootstrap) par genre de la personne interpellée, langue et chambre ; test d'inversion du genre | `xai_fairness.py` |

Tout ce qui s'apprend (substituts, vocabulaire TF-IDF) est ajusté **sur le train** ; le test sert seulement à
l'application. Les exemples affichés sont courts, sans nom propre ni chiffres de vote (règlement, art. 7bis).

Construction (après `scripts/01_convert_parquet.py`) :
```bash
$PY scripts/build_site_data.py --pred-test work/submissions/<soumission>.csv \
    --pred-train work/submissions/<meme_modele>_train_sample.csv --model-name "<nom du modèle>"   # ≈ 10-15 min
$PY scripts/build_site.py                                                                      # site/data/index.html
$PY -m http.server 8765 --directory site/data                                                  # http://localhost:8765
```
`--pred-train` contient les prédictions du **même** modèle sur un échantillon du train (id du train, format
y_test_zero, ~200 000 lignes). Quand le modèle change, il suffit de relancer les deux commandes : aucun chiffre
n'est écrit en dur dans la page. `site/data/` contient des extraits de discours : il n'est jamais versionné.
Option `?palette=` dans l'URL pour changer de palette de couleurs.

## Google Colab (entraînement final reproductible)
1. Copier sur Drive, dans `MyDrive/hickathon7/` : `work/train.parquet`, `work/test.parquet`, `work/external/`,
   `y_test_zero.csv`, `Features_dictionary_EN_FR.xlsx`, `sample_x_test.csv`, et les dossiers `work/teachers/`,
   `work/candidates/`, `work/artifacts/`, `work/submissions/` si l'on veut reprendre au lieu de tout recalculer.
2. Ouvrir `notebooks/hickathon7_pipeline.ipynb` ; Section 1 : `RETRAIN = True`, `RESUME = True`,
   `N_TRAIN_STUDENT = 50_000` pour l'essai réduit, puis 300 000 (Colab gratuit, ~12 Go de RAM) ou 0 (tout).
   La cellule détecte Colab, monte Drive et fixe `HICK_ROOT` ; chaque étape écrit son résultat sur Drive
   (reprise possible après coupure).

## Contrôle du code
```bash
$PY predict.py --input sample_x_test.csv --output predictions.csv --device auto
```
N'importe quel CSV au format de `x_test_final` est accepté (chemin en paramètre). Schéma vérifié et réparé si
besoin (id créés, source « inconnue », mode texte seul si des variables manquent), chaque réparation signalée.
Temps mesurés : voir [work/benchmarks.md](work/benchmarks.md) (élève TF-IDF : quelques secondes sur CPU).

## Références
- NRC VAD Lexicon — S. M. Mohammad (2018). *Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000 English Words.* ACL ;
  S. M. Mohammad (2025). *NRC VAD Lexicon v2: Norms for Valence, Arousal, and Dominance for over 55k English Terms.* arXiv:2503.23547. Usage non commercial, redistribution interdite.
- A. B. Warriner, V. Kuperman & M. Brysbaert (2013). *Norms of valence, arousal, and dominance for 13,915 English lemmas.* Behavior Research Methods 45, 1191–1207.
- C. Monnier & A. Syssau (2014). *Affective norms for French words (FAN).* Behavior Research Methods 46, 1128–1137.
- P. Bonin, A. Méot & A. Bugaiska (2018). *Concreteness norms for 1,659 French words: Relationships with other psycholinguistic variables and word recognition times.* Behavior Research Methods 50, 2366–2387.
- S. Buechel & U. Hahn (2017). *EmoBank: Studying the Impact of Annotation Perspective and Representation Format on Dimensional Emotion Analysis.* EACL. CC-BY-SA 4.0.
