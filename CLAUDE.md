# CLAUDE.md — Hi!ckathon 7 (Hi! PARIS) : valence / arousal des discours parlementaires

## Environnement
- Racine du projet : `/home/tuxae/alice/test` (appelée « ~/test » dans les consignes ; `~/test` n'existe pas).
- VM : RTX 5070 (12 Go libres), PyTorch 2.11 cu128, sm_120, bf16 OK ; 20 cœurs, ~39 Go de RAM.
- Venv **unique** : `hackathon-hi/` → utiliser `hackathon-hi/bin/python` et `hackathon-hi/bin/pip`. Ne jamais créer d'autre venv.
- **Développement sur la VM, entraînement final sur Google Colab** (reproductibilité) : le notebook doit tourner sur
  Colab avec RETRAIN = True (détection de Colab, montage de Drive, lecture du **parquet du train** depuis Drive ;
  RAM ~12 Go → float32, colonnes utiles seulement, vocabulaire TF-IDF plafonné, matrices creuses ; sauvegarde sur
  Drive après chaque étape, reprise possible ; pas de bf16 sur T4 → fp16 ou float32). Tester d'abord un entraînement
  réduit (~50 000 textes) et noter temps et RAM dans JOURNAL.md. `requirements.txt` avec versions exactes.
- Données brutes à la racine : `x_train_final.csv`, `x_test_final.csv`, `x_Italia.csv`, `y_test_zero.csv`,
  `sample_x_test.csv`, `Features_dictionary_EN_FR.xlsx`, `dictionnaire_thematiques_parlement.xlsx`.
- Arborescence : `src/` (modules), `scripts/` (points d'entrée), `work/` (artefacts, parquet, modèles, logs, soumissions).

## Objectif
Prédire pour chaque discours du test deux notes dans [0,1] : `valence_chunks_weighted_mean` et
`arousal_chunks_weighted_mean`. Deux leaderboards (un par cible), **10 soumissions au total**, classement dimanche 29/11 16h.
**Métrique : CCC de Lin** (confirmé le 28/11), par cible : CCC = 2Cov(y,p)/(Var y + Var p + (ȳ − p̄)²).
Pour p = m + λu : optimum m = ȳ, λ = τ/√ν, CCC* = ρ = corr(y, u). → critère de choix = **corrélation** ; la
prédiction finale doit avoir la moyenne et l'écart-type de la cible (pas de rétrécissement Ridge) ; erreur
d'échelle c → facteur 2c/(1+c²). Autres équipes ≈ 0,27 (V) / 0,13 (A) (sans doute T0 brut).

**IL N'Y A PAS DE y_train** : aucune vraie note.
- `y_test_zero.csv` est le **gabarit officiel de soumission** : ses zéros sont normaux (en-tête, id, ordre à reproduire).
- Ne jamais utiliser `samples/sample_y_test_zero.csv` (valeurs factices ; absent de ce serveur).

## Règles confirmées par les organisateurs et le coach (28/11)
1. **AUCUN modèle pré-entraîné** : ni XLM-R, ni Qwen, ni embeddings ou tokenizer issus d'un modèle pré-entraîné.
   Seuls des modèles entraînés **de zéro** par nous sont permis.
2. Données externes **autorisées** (lexiques notés par des humains, corpus annotés comme EmoBank), à citer avec licence.
3. `x_test_final` sert **UNIQUEMENT à l'inférence**. Tout ce qui s'apprend ou se règle (vocabulaire TF-IDF,
   standardisations, ACP, analyse factorielle, élèves, holdout) se fait sur le **TRAIN** uniquement ; sur le test on
   ne fait qu'appliquer. Exception : le centrage des soumissions et `calibrate.py` utilisent les moyennes du test
   (c'est la règle de calcul du score).
4. Colab / Colab Pro et nos GPU autorisés pour l'entraînement.
5. Jour J (contrôle du code) : uniquement prétraitement + prédiction, pas de réentraînement.
6. Soumission : `y_test_zero.csv` rempli (372 812 lignes, mêmes id, même ordre, valeurs dans [0,1]), **déposé sur
   HFactory par l'utilisateur** — Claude ne soumet jamais rien.
7. `sample_x_test.csv` n'est pas officiel (créé par l'utilisateur, pour les répétitions) : `predict.py` doit accepter
   n'importe quel fichier au bon format, chemin d'entrée en paramètre.

Conséquence : T2 (XLM-R/EmoBank), T3 (Qwen), T3d, C1, C_eq, tfidf_C1 et l'élève XLM-R sont **EXCLUS** du rendu
(chiffres gardés dans JOURNAL.md comme historique). Ne pas déposer sub03a (C1). Le notebook et `predict.py`
n'importent pas `transformers` ; le découpage en morceaux utilise un tokenizer simple (mots/regex).

## Données
- `x_train_final` : 869 896 lignes (id 0 → 869 895).
- `x_test_final` : 372 812 lignes (id 869 896 → 1 242 707), 93 203 par chambre.
- `x_Italia` : 438 394 lignes, sans id ni source. Ne pas y toucher.
- Colonnes : `id, clean_text, date, source` + 214 variables (familles A, B, D, F, G, H du dictionnaire ; E et I absentes).
- `source` ∈ {assemblee, senat, uk_commons, us_congress} ; textes FR ou EN.
- Familles B, D, G, H calculées sur une traduction anglaise **non fournie**.
- Faits : textes courts (médiane 15 mots Assemblée, 12 Sénat, 34 US, 68 UK) ; ~23-29 % de formules de procédure
  en France ; « ! » 3,4-3,7/texte en France, ~0 UK/US ; NRC : valence 0,56 (σ 0,065), arousal 0,46 (σ 0,058).
- **Train et test séparés par texte distinct** : 0 % des textes du test n'apparaît mot pour mot dans le train (4 chambres),
  alors que 24-38 % des textes français sont des doublons (« Quel est l'avis du Gouvernement ? » ×21 190 dans le
  train seulement ; « Très bien ! » ×8 185 dans le test seulement). Le test FR a plus de textes très courts
  (≤ 3 mots : 14-15 % contre 9,5-10 %) → σ(T0) plus grand (0,092 contre 0,078 à l'Assemblée). Holdout = groupes de
  textes identiques (`src/split.py`).
- Les organisateurs ont utilisé NRC VAD **v2.1** ramenée à [0,1] par (x+1)/2 (r = 0,94 sur l'anglais).

## Stratégie (tout PROPRE : aucun modèle pré-entraîné)
La cible est probablement une moyenne pondérée par taille de notes données à des morceaux du texte.
1. **Professeurs** par morceaux (fenêtres de mots + phrases, pondérés par la taille), V et A séparément :
   - T0 = `nrc_V_mean` / `nrc_A_mean` fournis ;
   - T4 = 1re composante principale des variables B et H orientées (≈ T0, candidat secondaire) ;
   - T1best = NRC VAD v2.1 par morceaux (phrases, négation, sans parenthèses) ;
   - T5 = normes de Warriner et al. (2013), textes anglais ;
   - T6 = lexique(s) affectif(s) natif(s) français notés par des humains (assemblee, senat) ;
   - T2_clean = TF-IDF + Ridge entraîné de zéro sur EmoBank ((v−1)/4), textes anglais.
   Pour chacun : couverture, corrélation avec T0 par chambre.
2. **Combinaison sur le TRAIN** : analyse factorielle à un facteur, un seul représentant NRC + T5, T6, T2_clean ;
   professeurs absents gérés (poids recalculés par motif de disponibilité, ou combinaison par langue :
   FR = NRC + T6 ; EN = NRC + T5 + T2_clean). Candidats C_clean (poids factoriels) et C_eq_clean (moyenne simple
   standardisée). Contrôle sur le test, sans rien réapprendre : fiabilités et distributions par chambre.
3. **Élèves PROPRES** (train seulement, holdout tiré du train) : tfidf_Cclean (TF-IDF mots + caractères + Ridge) ;
   si le temps le permet, petit réseau de zéro (CNN de caractères ou mini-Transformer 2-4 couches).
   Tête tabulaire : 14 variables A, F, G (ni nrc_* ni ctx_*), masquées sur 20 % des exemples + indicateur.
   Benchmark sur le même holdout : R² contre la pseudo-note, temps sur 10 000 lignes CPU et GPU.
4. **Calage CCC avec le leaderboard** : (ȳ, τ, κ) par sub01-03 ; chaque candidat soumis calé (ȳ, τ) → κ_j ;
   mélange w* = Σ⁻¹κ ré-étiré à (ȳ, τ).

Pour le score on **IMITE** la cible : on ne nettoie pas les textes ; chaque variante nettoyée/brute est un candidat.

## Soumissions (plan CCC)
- sub01 = T0 brut ; sub02 = T̄0 + 2,5·(T0 − T̄0) (vérifié, bornage 3 %) ; sub03 = T0 + 0,10 (469 valeurs V > 1, bornées).
- `scripts/calibrate.py --score FICHIER C_V C_A …` → ȳ, τ, κ, ρ_T0 (+ IC Monte-Carlo, `--digits 2`) ;
  sub04 = T0 calé (`make_submission.py --calibrated`), CCC prédit = ρ_T0 ; 4ᵉ équation pour le calage.
- sub05-08 : candidats calés (1 candidat V + 1 candidat A par soumission) → `measure_candidates.py` (κ_j) ;
  proposition V = tfidf_Cclean, S_fr, S_proc, T56 ; A = tfidf_Cclean, S_fr, T56, S_proc.
- sub09 : `blend.py` (w* = Σ⁻¹κ ré-étiré à ȳ, τ ; `--save-final` pour predict.py) ; sub10 réserve.
- Les anciennes sub03a/b et C1 sont dans `work/submissions/EXCLU_NE_PAS_DEPOSER/`.
- Test du calage (cibles synthétiques, 2 décimales) : ± 0,005 sur ȳ, τ NON garanti (jusqu'à 0,015) ; le CCC de
  T0 calé reste à ≤ 0,014 de ρ_T0.

## Décisions prises (28/11)
- Morceaux : la note d'un texte = moyenne des notes des morceaux pondérée par leur taille. Pas de troncature.
- Tête de l'élève : familles A, F, G seulement ; **exclure nrc_* et ctx_*** ; `ctx_high_arousal_fraction` est un
  doublon exact de `nrc_A_fraction_above_060` : à retirer partout. Variante « avec nrc/ctx » = candidat éventuel.
- `predict.py` applique le calage final s'il existe (`<élève>/final_calibration.json` : constantes du test, jamais
  recalculées sur le fichier d'entrée ; repli sur l'élève seul calé si une composante manque).
- `predict.py` vérifie le schéma : id créé s'il manque, source = "inconnue", mode texte seul si des variables
  manquent (ou pour les lignes avec NaN), chaque réparation signalée (jeu allemand possible).

## Notebook de rendu (`notebooks/hickathon7_pipeline.ipynb`), autonome
- §1 configuration (chemins configurables, détection Colab/Drive, RETRAIN = False, DEVICE = "auto", graines) ;
  §2 toutes les classes (DataLoader, Teacher et sous-classes, FactorCombiner, Student, Calibrator, SubmissionWriter),
  recopiées depuis `src/` par `scripts/build_notebook.py` ; aucun import de `src/`.
- Puis données, professeurs, combinaison, élève, calage et soumission (tableaux, graphiques), « Contrôle du code »
  (10 000 lignes, temps affiché). « Restart & Run All » sans erreur avec RETRAIN = False, CPU comme GPU.
- Dossier de rendu (notebook + poids des élèves propres + requirements.txt), taille indiquée, pour HFactory.

## Règles
- Code propre et noté : modules, classes/fonctions, docstrings, **commentaires en français**.
- Toute étape apprise est ajustée **une fois sur le train**, sauvegardée dans `work/`, puis seulement appliquée.
- Lexique NRC et tout lexique non redistribuable : dans `work/external/`, exclu par `.gitignore`.
- Citer NRC VAD, Warriner, EmoBank et les normes françaises utilisées, avec leur licence.
- float32 pour données et modèles ; float64 pour covariances et calage.
- Calculs de plus de 10 minutes : dans tmux, avec logs dans `work/logs/`.
- Documenter chaque étape dans `work/JOURNAL.md` (choix, raison, commandes, temps, chiffres, conséquences) ;
  tenir README.md et benchmarks.md à jour.
- S'arrêter et demander seulement si : un calcul dépasse 30 min, un téléchargement ou une licence pose problème,
  ou un résultat contredit CLAUDE.md. Ne jamais rien soumettre.

## Références
- Mohammad, S. M. (2018/2025). NRC VAD Lexicon. https://saifmohammad.com/WebPages/nrc-vad.html
- Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. Biometrics 45, 255–268.
- Warriner, A. B., Kuperman, V. & Brysbaert, M. (2013). Norms of valence, arousal, and dominance for 13,915
  English lemmas. Behavior Research Methods 45, 1191–1207.
- Buechel, S. & Hahn, U. (2017). EmoBank. EACL.
