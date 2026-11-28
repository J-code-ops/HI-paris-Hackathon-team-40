# Journal de bord — Hi!ckathon 7

Toutes les commandes se lancent depuis `/home/tuxae/alice/test` avec `PY=hackathon-hi/bin/python`.
Les durées sont des durées réelles mesurées sur la VM (RTX 5070 12 Go, 20 cœurs, 39 Go de RAM).

---

## Étape 0 — Mise en place (28/11, ~01:55)

**Fait**
- Vérifié que la copie des CSV était terminée : tailles stables à 2 s d'intervalle, dernière ligne complète,
  aucun processus d'écriture ouvert.

  | Fichier | Octets | Attendu |
  |---|---|---|
  | x_train_final.csv | 1 988 534 457 (1,85 Gio) | ~1,9 Go |
  | x_test_final.csv | 857 608 535 (818 Mio) | ~818 Mo |
  | y_test_zero.csv | 4 343 701 (4,1 Mio) | ~4,1 Mo |
  | sample_x_test.csv | 22 739 856 (21,7 Mio) | ~22 Mo |
  | x_Italia.csv | 953 306 084 (910 Mio) | — (non utilisé pour l'instant) |
- Créé `CLAUDE.md` (contexte complet), `README.md`, `src/`, `scripts/`, `work/{logs,submissions}`.
- Constaté que `~/test` n'existe pas : le projet est dans `/home/tuxae/alice/test` (venv compris).
- Venv : torch 2.11.0+cu128 (CUDA OK, capacité (12, 0)), transformers 5.24, pandas 3.1, pyarrow 26,
  scikit-learn 1.9, scipy 1.17. Disque : 80 Go libres (88 % occupé) → surveiller les sauvegardes de modèles.
- Correction ensuite apportée à CLAUDE.md : `y_test_zero.csv` est le **gabarit officiel** (zéros normaux) ;
  le fichier à valeurs factices est `samples/sample_y_test_zero.csv`, absent du serveur.

**Ajouts d'organisation**
- `src/config.py` centralise chemins et faits attendus (nombre de lignes, plages d'id) ; fixe `HF_HOME` sur
  `work/hf_cache` avant tout import de transformers.
- XLM-R-base téléchargé dans `work/hf_cache` (1,1 Go ; poids safetensors + tokenizer uniquement) :
  ```bash
  HF_HOME=$PWD/work/hf_cache $PY -c "from huggingface_hub import snapshot_download; \
    snapshot_download('FacebookAI/xlm-roberta-base', allow_patterns=['config.json','model.safetensors', \
    'tokenizer.json','sentencepiece.bpe.model','tokenizer_config.json'])"
  ```

---

## Étape 1 — Conversion en parquet (28/11, ~02:15) — **23 s**

**Commande**
```bash
$PY scripts/01_convert_parquet.py | tee work/logs/01_convert.log
```
Code : `src/data.py` (`csv_to_parquet`), `scripts/01_convert_parquet.py` (conversion + contrôles).

**Choix et raisons**
- *Lecteur en flux pyarrow* (`pyarrow.csv.open_csv`, blocs de 64 Mo) plutôt que `pandas.read_csv(chunksize)` :
  parseur C++ multi-thread, ~10× plus rapide, mémoire bornée (on écrit chaque bloc aussitôt lu).
- *Types imposés* (id int64, texte/date/source chaîne, 214 variables float32) au lieu de l'inférence :
  l'inférence ne voit que le premier bloc et peut se tromper plus loin ; float32 = règle du projet et ~précision
  des CSV (9 chiffres significatifs).
- *`newlines_in_values=True`* : des discours peuvent contenir des retours à la ligne entre guillemets.
- *Textes non modifiés* (une chaîne vide reste vide) : on imite la cible, on ne nettoie rien.
- *zstd*, groupes de 100 000 lignes ; écriture dans un `.tmp` puis renommage (un parquet présent est complet).

**Résultats** (`work/logs/01_convert.json`)

| | train | test |
|---|---|---|
| lignes | 869 896 ✓ | 372 812 ✓ |
| id | 0 → 869 895, uniques, triés ✓ | 869 896 → 1 242 707, uniques, triés ✓ |
| par chambre | 217 474 × 4 | 93 203 × 4 ✓ |
| textes vides | 0 | 0 |
| valeurs manquantes (214 variables) | 0 | 0 |
| temps / taille parquet | 14,9 s / 487 Mo | 6,6 s / 213 Mo |
| dates | 1988-11-22 → 2026-06-17 | identiques |

**Constats utiles pour la suite**
- Les faits de CLAUDE.md sont tous vérifiés. Le train est lui aussi équilibré par chambre (217 474 chacune).
- NRC sur le train : `nrc_V_mean` 0,560 (σ 0,064), `nrc_A_mean` 0,461 (σ 0,057) — conforme.
- **Textes sans aucun mot NRC** : 6 597 au train (0,76 %), 1 798 au test, surtout au Sénat et à l'Assemblée
  (« Favorable. », « Bravo ! », « No. »). Pour eux, toutes les variables NRC valent **exactement 0,5** (valeur
  neutre par défaut des organisateurs). On garde ce 0,5 (on imite). Si la cible note ces textes autrement,
  c'est un levier simple à tester plus tard.
- **`ctx_high_arousal_fraction` est strictement identique à `nrc_A_fraction_above_060`** (écart max 0, r = 1).
- Valeurs extrêmes `nrc_V_mean` ∈ {0, 1} sur quelques centaines de textes à un seul mot NRC (4 % des textes
  ont un seul mot NRC) : normal, pas une anomalie.
- Les plages de dates et la répartition par chambre sont identiques au train et au test : tirage aléatoire
  probable. Mais le test français contient un peu plus de textes très courts en mots NRC
  (≤ 2 mots NRC : Assemblée 20,7 % au test contre 17,6 % au train ; Sénat 20,4 % contre 16,6 % ;
  médiane de mots 18 contre 15 et 15 contre 12) → σ de T0 plus grand au test en France (voir étape 2).

---

## Étape 2 — Professeurs T0 et T4, soumissions 1 et 2 (28/11, ~02:22) — **2,5 s**

**Commandes**
```bash
$PY scripts/02_teachers_t0_t4.py | tee work/logs/02_teachers.log
$PY scripts/check_submission.py work/submissions/*.csv
```
Code : `src/teachers.py` (T0, classe `OrientedPCA1`), `src/submission.py` (écriture alignée sur le gabarit +
validation), `scripts/02_teachers_t0_t4.py`, `scripts/check_submission.py`.

**Choix et raisons**
- *T0* = `nrc_V_mean`, `nrc_A_mean` tels quels (aucun apprentissage).
- *T4* = 1re composante principale des variables orientées de CLAUDE.md (les variables « − » multipliées
  par −1), **standardisées** (sinon les fractions, de variance plus grande, domineraient les moyennes).
  ACP faite à la main (`numpy.linalg.eigh` sur la matrice de corrélation en float64) : 10 lignes, transparent,
  et les paramètres tiennent dans un JSON lisible (`work/artifacts/t4_pca_{V,A}.json`).
- *Ajustement sur le train seulement*, puis application au train et au test (règle « ajusté une fois »).
  Le test aurait pu être inclus (non supervisé) ; le train seul suffit (870 k lignes, même distribution)
  et garantit que les paramètres ne dépendent pas des données évaluées.
- *Signe* : orienté pour corréler positivement avec la moyenne NRC. *Échelle* : z-score de la composante
  ramené à la moyenne et à l'écart-type de T0 **sur le train** (0,560 / 0,064 et 0,461 / 0,057).
- *Doublon* `ctx_high_arousal_fraction` : gardé pour respecter la spécification (son information compte donc
  double dans T4-A). Variante sans doublon calculée pour mesurer l'effet : **r = 0,986** avec T4-A sur le test
  → effet faible, on garde la spécification.
- *Soumission 2* : centre = moyenne de T0 sur le test, facteur 2,5, puis bornage [0,1].
  But : comparer 1 et 2 au leaderboard dit si la métrique est une corrélation² (scores égaux, sauf l'effet
  du bornage) ou 1−SSE/SST (scores différents), et dans quel sens corriger l'échelle.
- *Écriture des soumissions* : prédictions réalignées par id sur `y_test_zero.csv`, 7 décimales, bornage
  [0,1], puis validation automatique (en-tête, 372 812 lignes, mêmes id dans le même ordre, aucun NaN,
  valeurs dans [0,1], non constante).

**Poids de l'ACP**

| T4-V (variance expliquée 48,9 %) | poids | | T4-A (variance expliquée 62,1 %) | poids |
|---|---|---|---|---|
| + nrc_V_mean | 0,441 | | + nrc_A_mean | 0,463 |
| + nrc_V_median | 0,390 | | + nrc_A_median | 0,422 |
| + nrc_V_q10 | 0,342 | | + nrc_A_q10 | 0,276 |
| + nrc_V_q90 | 0,303 | | + nrc_A_q90 | 0,394 |
| + nrc_V_fraction_above_060 | 0,355 | | + nrc_A_fraction_above_060 | 0,349 |
| + ctx_extreme_positive_fraction | 0,340 | | + ctx_high_arousal_fraction | 0,349 |
| + ctx_positive_high_arousal_fraction | 0,128 | | − nrc_A_fraction_below_040 | 0,363 |
| − nrc_V_fraction_below_040 | 0,271 | | | |
| − ctx_extreme_negative_fraction | 0,273 | | | |
| − ctx_negative_high_arousal_fraction | 0,197 | | | |

Valeurs propres V : 4,89 / 2,15 / 0,93… ; A : 4,35 / 1,63 / 0,66… (une 2e composante non négligeable :
probablement la « dispersion » des notes de mots, distincte de leur niveau).

**Statistiques par chambre** (`work/teachers/stats_t0_t4.csv`)

| split | chambre | T0-V moy (σ) | T4-V moy (σ) | r(T0,T4) V | T0-A moy (σ) | T4-A moy (σ) | r(T0,T4) A |
|---|---|---|---|---|---|---|---|
| train | toutes | 0,560 (0,064) | 0,560 (0,064) | 0,976 | 0,461 (0,057) | 0,461 (0,057) | 0,965 |
| train | assemblée | 0,550 (0,078) | 0,551 (0,078) | 0,973 | 0,454 (0,075) | 0,453 (0,073) | 0,972 |
| train | sénat | 0,543 (0,070) | 0,545 (0,068) | 0,976 | 0,454 (0,065) | 0,451 (0,062) | 0,965 |
| train | UK | 0,570 (0,044) | 0,567 (0,046) | 0,978 | 0,467 (0,033) | 0,468 (0,036) | 0,960 |
| train | US | 0,578 (0,051) | 0,577 (0,053) | 0,978 | 0,470 (0,041) | 0,473 (0,043) | 0,959 |
| test | toutes | 0,564 (0,074) | 0,564 (0,073) | 0,983 | 0,459 (0,057) | 0,461 (0,057) | 0,966 |
| test | assemblée | 0,556 (0,092) | 0,557 (0,090) | 0,984 | 0,450 (0,073) | 0,451 (0,070) | 0,974 |
| test | sénat | 0,554 (0,091) | 0,555 (0,090) | 0,986 | 0,450 (0,064) | 0,451 (0,063) | 0,966 |
| test | UK | 0,570 (0,047) | 0,567 (0,048) | 0,979 | 0,467 (0,037) | 0,468 (0,044) | 0,961 |
| test | US | 0,577 (0,051) | 0,576 (0,053) | 0,978 | 0,470 (0,041) | 0,473 (0,043) | 0,959 |

T4 hors de [0,1] : ≤ 0,05 % des textes (bornés seulement au moment de soumettre).

**Soumissions générées** (non envoyées) — `scripts/check_submission.py` : les deux sont **OK**

| fichier | V moy / σ | A moy / σ | part bornée à 0 ou 1 |
|---|---|---|---|
| `sub01_T0_raw.csv` | 0,5640 / 0,0739 | 0,4593 / 0,0565 | — (min 0, max 1 natifs) |
| `sub02_T0_stretch2.5.csv` | 0,5636 / 0,1556 | 0,4614 / 0,1295 | V 3,0 % ; A 2,4 % |

**Ce que cela veut dire pour la suite**
- **T4 ≈ T0 (r = 0,96–0,98)** : les variables B/H sont presque toutes des résumés de la même distribution de
  notes NRC des mots. T4 n'apporte presque pas d'information indépendante. Dans l'analyse factorielle, T0 et
  T4 auront des erreurs très corrélées, ce qui viole l'hypothèse d'erreurs indépendantes du modèle à un
  facteur : ρ² serait surestimé. → Il faut des professeurs **d'une autre famille** (T2 EmoBank, T3 LLM)
  pour que la combinaison ait un sens ; T0 et T4 ne devraient y entrer qu'à travers l'un des deux.
- Le bornage de la soumission 2 touche 2-3 % des valeurs (les textes à 1-2 mots NRC, à 0 ou 1) : il réduit un
  peu l'écart entre les formules de R², à garder en tête en lisant le leaderboard.
- Le σ plus grand du test en France vient des textes plus courts : la variance d'une moyenne de mots dépend
  du nombre de mots. Une cible « par morceaux » pondérée par la taille sera sans doute moins sensible à ce
  bruit que NRC → piste de calage par longueur.

---

## Étape 3 — Benchmark de l'élève sur la pseudo-note T4 (28/11, 02:24 → 03:31)

Code : `src/split.py` (holdout), `src/metrics.py` (R²), `src/student.py` (élève XLM-R),
`scripts/03a_tfidf_ridge.py`, `scripts/03b_xlmr_benchmark.py`. Résultats bruts : `work/benchmarks/*.json`.

**Organisation**
- 3a (CPU) et 3b (GPU) lancés **en parallèle** dans deux sessions tmux (`tfidf`, `xlmr`) : ils n'utilisent pas
  la même ressource (le TF-IDF de scikit-learn est surtout mono-cœur ; XLM-R occupe le GPU et 1 cœur).
- **Holdout commun** : 5 % de train ∪ test = 62 135 textes (tirage unique, graine fixe, sauvegardé dans
  `work/artifacts/holdout_ids.npy`), ~15 500 par chambre. Pourquoi train ∪ test : l'élève sera entraîné sur
  les deux (pseudo-notes seulement), le holdout doit représenter ce mélange.
- **Échantillons emboîtés** : les 200 000 textes de XLM-R sont exactement ceux de la taille 200 000 du
  TF-IDF → comparaison à données égales.
- Ce qu'on mesure : **à quel point l'élève reproduit le professeur T4** sur des textes jamais vus. Ce n'est pas
  une mesure de la qualité face à la vraie cible (inconnue). R² calculé des deux façons (1−SSE/SST et corr²).

### 3a — TF-IDF mots + caractères + Ridge (CPU)

**Commande**
```bash
tmux new -d -s tfidf "$PY scripts/03a_tfidf_ridge.py --sizes 50000 200000 600000 2>&1 | tee work/logs/03a_tfidf_ridge.log"
```
**Choix** : mots 1-2 grammes (motif qui garde aussi `!`, `?`, `…` comme jetons) + `char_wb` 2-5 grammes,
`sublinear_tf`, minuscules, vocabulaires plafonnés à 300 000 chacun, float32. Ridge multi-sortie (V, A),
solveur `lsqr`, alpha choisi parmi {0,5 ; 1 ; 2 ; 4 ; 8} sur 10 % de l'échantillon d'entraînement (le holdout
n'intervient pas dans le choix). TF-IDF ajusté sur l'échantillon d'entraînement puis appliqué au holdout.
- Essai préalable sur 20 000 textes (R² holdout V 0,642, A 0,623) pour valider le script et chronométrer :
  la vectorisation par caractères domine le temps ; à alpha égal, `lsqr` donne le même R² que `sparse_cg`
  en 4,0 s contre 6,5 s → `lsqr` retenu.
- Pas d'ajustement sur les 1,18 M textes : la matrice creuse (~800 non-zéros/texte) et la vectorisation
  scikit-learn dépasseraient la RAM / le temps raisonnable ; une **courbe d'apprentissage** (50 k, 200 k,
  600 k) répond mieux à la question « combien gagne-t-on avec plus de données ».

**Résultats** (holdout 62 135 textes ; R² = 1−SSE/SST ; corr² identique à ±0,0005 près)

| n entraînement | alpha | variables | temps total (choix d'alpha + réajustement) | V toutes | V AN | V Sénat | V UK | V US | A toutes | A AN | A Sénat | A UK | A US | σ préd/σ prof (V / A) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 000 | 1 | 310 208 | 76 s + 79 s | 0,698 | 0,634 | 0,710 | 0,648 | 0,809 | 0,676 | 0,650 | 0,643 | 0,639 | 0,778 | 0,83 / 0,83 |
| 200 000 | 1 | 503 928 | 507 s + 241 s | 0,764 | 0,712 | 0,772 | 0,731 | 0,850 | 0,745 | 0,724 | 0,718 | 0,725 | 0,826 | 0,88 / 0,87 |
| 600 000 | 1 | 600 000 | 2 119 s + 825 s | **0,796** | 0,751 | 0,800 | 0,776 | 0,869 | **0,778** | 0,757 | 0,754 | 0,767 | 0,847 | 0,90 / 0,89 |

- Durée totale du script : 02:27 → 03:31 (**64 min**), RAM max ~13 Go (processus), un seul cœur la plupart du temps.
- alpha = 1 retenu à toutes les tailles ; à 600 000 les deux vocabulaires atteignent leur plafond (300 000 chacun).
- Prédiction du holdout : 0,2 s (hors vectorisation) — le coût est entièrement dans la vectorisation.

### 3b — XLM-R-base, bf16, max_len 256, lots triés par longueur, 200 000 textes, 1 époque (GPU)

**Commande**
```bash
tmux new -d -s xlmr "$PY scripts/03b_xlmr_benchmark.py --n-train 200000 --max-len 256 2>&1 \
  | grep --line-buffered -v -E 'Token indices sequence length|Loading weights' | tee work/logs/03b_xlmr_benchmark.log"
```
**Choix**
- Moyenne masquée des états cachés + Dropout 0,1 + Linear(768 → 2) ; texte seul (n_tab = 0) pour comparer au
  TF-IDF. Cibles standardisées (moyenne / σ de l'échantillon d'entraînement, sauvegardés avec le modèle).
- AdamW fusionné, lr 3e-5 (encodeur) / 1e-3 (tête), décroissance de poids 0,01, montée linéaire 6 % puis
  décroissance linéaire, écrêtage des gradients à 1. Poids float32, calcul bf16 (autocast), attention SDPA.
- **Lots à budget de jetons** : tri par longueur (+ léger bruit), lots de ≤ 12 288 jetons paddés et
  ≤ 256 textes, ordre des lots mélangé. Les textes sont courts (médiane 53 jetons XLM-R) : un lot fixe paddé
  à 256 gaspillerait l'essentiel du calcul.
- Avant le lancement, test mémoire sur le pire lot (64 × 256 = 16 384 jetons) : 10,55 Go, 0,22 s/pas.

**Incident 1 — OOM au 1er essai** (log `work/logs/03b_xlmr_benchmark_essai1_OOM.log`) : avec un budget de
16 384 jetons, plantage au pas ~100/1 359 (« 10,51 Gio alloués, 856 Mio réservés mais inutilisés,
capacité 11,59 Gio »). Cause : fragmentation de l'allocateur par les formes de lots variables, sur une carte
dont seuls 11,59 Gio sont utilisables. Correctifs : `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
(fixé dans `src/config.py`) et budget ramené à 12 288 jetons. 2e essai sans incident, pic 9,05 Go.
**Incident 2 (mineur)** : un `grep` sans `--line-buffered` dans le tube retenait le log jusqu'à la fin ;
corrigé pour le 2e essai et dans le README.

**Tokenisation du corpus complet** (1 242 708 textes, 87,6 s, 20 cœurs)
- Longueur en jetons XLM-R (avec `<s>` `</s>`) : médiane 53, p90 292, p99 484, p99,9 510, **max 629**.
- **12,6 % des textes dépassent 256 jetons** et sont tronqués (on garde le début) : Assemblée 8,3 %,
  Sénat 11,0 %, UK 9,2 %, **US 22,1 %**.
- Jetons après troncature : 77,8 M (train, 870 k textes), 111,9 M (train ∪ test).

**Résultats**

| mesure | valeur |
|---|---|
| entraînement 200 000 textes (17,9 M jetons, 1 680 pas) | **281 s (4 min 41 s)** |
| débit entraînement | **712 textes/s**, 63 800 jetons réels/s |
| mémoire GPU max (entraînement) | **9,05 Go** (`max_memory_allocated`) ; ~11,5 Go réservés vus par nvidia-smi |
| inférence holdout 62 135 textes | 23,6 s → **2 635 textes/s**, pic 2,95 Go |
| inférence CPU (8 threads, TF-IDF en parallèle) | ~34 textes/s → 10 000 lignes ≈ 5 min |

| chambre | V r2_sse | V corr² | V σ préd/σ prof | A r2_sse | A corr² | A σ préd/σ prof |
|---|---|---|---|---|---|---|
| toutes | **0,783** | 0,788 | 0,96 | **0,745** | 0,746 | 0,89 |
| assemblée | 0,743 | 0,746 | 0,92 | 0,736 | 0,736 | 0,87 |
| sénat | 0,766 | 0,773 | 0,96 | 0,710 | 0,711 | 0,87 |
| UK | 0,784 | 0,787 | 0,95 | 0,695 | 0,696 | 0,84 |
| US | 0,871 | 0,884 | 1,06 | 0,836 | 0,843 | 1,00 |

**Extrapolation** (temps ∝ jetons, car le budget de jetons par lot est fixe ; même distribution de longueurs)
- 1 époque sur le train complet (870 k textes, 77,8 M jetons) : **≈ 20 min 20 s**.
- 1 époque sur train ∪ test (1,24 M textes, 111,9 M jetons) : **≈ 29 min 15 s**.
- Inférence du test (372 812 textes) : ≈ 2 min 20 s ; 10 000 lignes du contrôle live : ≈ 4 s sur GPU.
- Modèle sauvegardé : `work/models/bench_xlmr_T4/` (1,1 Go ; 1 sauvegarde sur 2 autorisées).

### Interprétation

1. **T4 est une note lexicale, donc très bien imitée par un modèle « sac de mots »**. À données égales
   (200 000 textes), XLM-R 1 époque ne bat le TF-IDF que de +0,019 en valence (0,783 contre 0,764) et fait
   jeu égal en arousal (0,745 contre 0,745). Le TF-IDF sur 600 000 textes (0,796 / 0,778) dépasse XLM-R sur
   200 000. Logique : T4 est une fonction de la moyenne des notes NRC des **mots** de la traduction anglaise ;
   le contexte (négation, ironie, portée) qu'apporte XLM-R n'existe pas dans T4.
2. **Ce benchmark mesure la fidélité au professeur, pas le score attendu.** Un élève parfait sur T4 ne ferait
   pas mieux que T4 lui-même au leaderboard. L'intérêt de XLM-R apparaîtra avec une pseudo-note
   contextuelle (T2 EmoBank, T3 LLM, combinaison factorielle) ; il faudra refaire ce même benchmark (même
   holdout, même échantillon) sur cette pseudo-note avant de décider du modèle final.
3. **Gain avec les données** (TF-IDF) : +0,066 de 50 k à 200 k, +0,032 de 200 k à 600 k en V (≈ +0,03 par
   triplement). XLM-R n'a vu que 200 000 textes une fois ; le corpus complet (1,18 M hors holdout) lui
   donnerait très probablement un gain au moins comparable, pour ≈ 28 min par époque.
4. **Rétrécissement** : σ des prédictions / σ du professeur = 0,83-0,96 (moins pour l'arousal). corr² ≈ r2_sse
   ici (pas de biais), mais si la métrique est 1−SSE/SST, l'échelle devra être recalée (p = m + λ·u).
5. **Arousal plus difficile pour XLM-R**, surtout UK (0,695) : c'est la chambre où σ(T4-A) est le plus
   petit (0,036) → rapport signal / bruit de traduction le plus faible.
6. **US = chambre la mieux prédite** (0,87 / 0,84) malgré 22 % de textes tronqués à 256 jetons : la troncature ne
   pénalise pas l'imitation d'une moyenne (le début du texte suffit à estimer la moyenne des mots). Pour une
   cible « moyenne pondérée par morceaux », un découpage en morceaux (au lieu de la troncature) reste
   l'option la plus fidèle et coûte le même nombre de jetons.
7. **Faisabilité** : 1 époque sur train ∪ test ≈ 29 min ; inférence du test ≈ 2 min 20 s ; contrôle live
   10 000 lignes ≈ 4 s (GPU) / ≈ 5 min (CPU). Mémoire : 9 Go sur 11,6 utilisables avec un budget de 12 288
   jetons — pas de marge pour un modèle plus gros (XLM-R-large) sans gel de couches ni accumulation.

---

## Décisions du 28/11 (après l'étape 3)
1. Textes longs : découpage en fenêtres de 256 jetons XLM-R, notes pondérées par la taille (comme la cible).
   CLAUDE.md corrigé : max 629 jetons XLM-R, p99 = 484 (au lieu de « max ~470 tokens »).
2. Pas d'entraînement long de l'élève sur T4 ; les 2 époques complètes sont réservées à la pseudo-note finale.
3. Tête de l'élève : familles A, F, G seulement (pas de nrc_*/ctx_*) ; variante « avec nrc/ctx » gardée comme
   candidat ; `ctx_high_arousal_fraction` (doublon) retiré.
Nouveau module commun : `src/chunking.py` (fenêtres de 254 jetons de contenu + `<s>` `</s>`, sans
chevauchement ; note du texte = moyenne des fenêtres pondérée par leur nombre de jetons de contenu).

---

## Étape 4a — T1 : lexique NRC VAD par morceaux (28/11, ~04:20) — **33 s** de calcul

**Téléchargements** (`work/external/nrc/`, non redistribuable)
```bash
curl -sL -o work/external/nrc/NRC-VAD-Lexicon-v2.1.zip https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon-v2.1.zip
curl -sL -o work/external/nrc/NRC-VAD-Lexicon-v1.zip   https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip
# extraction avec zipfile (unzip absent de la VM) dans work/external/nrc/{v1,v21}
```
**Licence (README, section IX)** : usage libre pour la **recherche et l'enseignement non commerciaux** ;
citer les articles ; **pas de redistribution** (renvoyer vers la page du lexique) ; usage commercial sur
licence. → Compatible avec un hackathon étudiant ; le lexique reste dans `work/external/` et ne doit être
copié ni dans un dépôt public ni dans un livrable. À citer :
- S. M. Mohammad (2025). *NRC VAD Lexicon v2: Norms for Valence, Arousal, and Dominance for over 55k English
  Terms.* arXiv:2503.23547.
- S. M. Mohammad (2018). *Obtaining Reliable Human Ratings of Valence, Arousal, and Dominance for 20,000
  English Words.* ACL. — Page : http://saifmohammad.com/WebPages/nrc-vad.html

**Quelle version ? — découverte importante.** Premier essai avec la v1 ([0,1], 19 970 mots, traduction FR
fournie) : sur 2 000 textes anglais, couverture 0,40 contre 0,66-0,72 pour `nrc_word_coverage` des
organisateurs, et r(T1, `nrc_V_mean`) ≈ 0,6 seulement. Test avec la **v2.1** (54 801 termes sur [−1,1],
ramenés à [0,1] par (x+1)/2), moyenne simple des mots :

| | r V | r A | couverture (orga) | moyenne V (orga) |
|---|---|---|---|---|
| UK | 0,940 | 0,913 | 0,71 (0,72) | 0,578 (0,570) |
| US | 0,941 | 0,904 | 0,62 (0,63) | 0,585 (0,580) |

→ **Les organisateurs ont utilisé la v2.1** (ramenée à [0,1]). Elle n'a pas de traduction : pour le français,
on prend les paires (anglais → français) de la traduction v1 et on donne au mot français la note v2.1 de
son mot anglais (moyenne si plusieurs) → même échelle pour les deux langues. Lexiques finaux : anglais
44 728 mots (termes d'un seul mot), français 13 290 mots.

**Commande**
```bash
$PY scripts/04a_t1_nrc_chunks.py --workers 12 | tee work/logs/04a_t1_nrc_chunks.log
```
Code : `src/lexicon.py` (règles détaillées dans la docstring), `scripts/04a_t1_nrc_chunks.py`.
Variantes : découpage `sent` (phrases) / `w128` (fenêtres de 128 mots) × négation `neg0`/`neg1`
(valence retournée v → 1 − v dans les 3 mots suivant une négation) × parenthèses `par1` (gardées) /
`par0` (texte entre ( ) et [ ] retiré). Morceau sans mot trouvé = 0,5 ; poids = nombre de mots du morceau.

**Résultats** (test ; `work/teachers/t1_summary.csv`)
- Vitesse : ~4 200 textes/s/cœur ; 12 processus → train 22 s, test 11 s.
- Couverture T1 : Assemblée 0,43, Sénat 0,45 (le français souffre : 13 k mots traduits, pas de
  lemmatisation) ; UK 0,76, US 0,67.
- r(T1, T0) pour V : 0,92-0,95 en anglais (w128), 0,59-0,66 en français ; pour A : 0,86-0,89 en anglais,
  **0,24-0,27 seulement en français**.
- Les parenthèses ne changent presque rien (r identiques à 0,01 près) ; `w128` ≥ `sent` en anglais ; la
  négation fait baisser r avec T0 (normal : T0 n'en tient pas compte).

**Ce que cela veut dire** : pour l'anglais, T1 ≈ T0 (même lexique, même texte) ; le gain possible est le
découpage et la négation. Pour le français, T1 est une vraie seconde vue (texte original contre traduction),
mais plus bruitée. Le choix de la meilleure variante NRC se fait à l'étape d, contre T2 et T3.

---

## Étape 4b — T2 : XLM-R-base réglé sur EmoBank (28/11, ~04:16) — **11 min 25 s**

**Téléchargement** : `https://raw.githubusercontent.com/JULIELab/EmoBank/master/corpus/emobank.csv` (+ README)
dans `work/external/emobank/`. **Licence CC-BY-SA 4.0** (README). 10 062 phrases (1 texte vide retiré),
découpage officiel train 8 062 / dev 1 000 / test 1 000. À citer : S. Buechel & U. Hahn (2017),
*EmoBank: Studying the Impact of Annotation Perspective and Representation Format on Dimensional Emotion
Analysis*, EACL ; et (2017) *Readers vs. Writers vs. Texts: Coping with Different Perspectives of Text
Understanding in Emotion Annotation*, LAW.

**Commande**
```bash
tmux new -d -s t2 "$PY scripts/04b_t2_emobank.py --epochs 6 2>&1 | grep --line-buffered -v 'Token indices' | tee work/logs/04b_t2_emobank.log"
```
**Choix** : architecture de l'élève (moyenne masquée + Linear), lots de 32 phrases, lr 2e-5 / tête 1e-3,
6 époques avec montée sur 10 % des pas ; meilleure époque choisie sur le **dev** (R² moyen V, A) ;
**test** lu une seule fois. Application : fenêtres de 256 jetons, moyenne pondérée, puis (v − 1)/4.
`src/student.train` a reçu un rappel `on_epoch_end` (évaluation sur le dev sans casser l'ordonnanceur).

**Résultats EmoBank** (`work/benchmarks/t2_emobank.json`)

| époque | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| dev R² V | 0,499 | 0,509 | 0,526 | **0,542** | 0,540 | 0,552 |
| dev R² A | **0,323** | 0,309 | 0,282 | 0,282 | 0,260 | 0,238 |

Époque retenue : 4. **Test EmoBank : V R² 0,549 (r 0,756) ; A R² 0,262 (r 0,545).** Ordre de grandeur de la
littérature (A nettement plus difficile que V sur EmoBank). Entraînement 6 époques : ~70 s (700 phrases/s).
L'arousal sur-apprend dès la 2e époque : **piste** = choisir l'époque par dimension (A à l'époque 1, gain
attendu ≈ +0,04 de R² dev).

**Application** : train 869 896 textes → 979 830 fenêtres en 424 s ; test 372 812 → 420 857 fenêtres en
188 s (≈ 2 600 fenêtres/s) ; 12,8 % des textes ont plus d'une fenêtre. Modèle : `work/models/t2_emobank/`
(2e sauvegarde ; plafond atteint → l'élève de l'étape e ne sera pas sauvegardé).

| test | T2-V moy (σ) | T2-A moy (σ) | r(T0,T2) V | r(T1 w128 neg1, T2) V | r(T0,T2) A |
|---|---|---|---|---|---|
| toutes | 0,504 (0,068) | 0,522 (0,056) | 0,44 | 0,54 | 0,21 |
| assemblée | 0,503 (0,080) | 0,533 (0,073) | 0,45 | 0,57 | 0,26 |
| sénat | 0,511 (0,078) | 0,529 (0,073) | 0,47 | 0,59 | 0,22 |
| UK | 0,489 (0,053) | 0,514 (0,025) | 0,42 | 0,44 | 0,23 |
| US | 0,513 (0,052) | 0,511 (0,028) | 0,46 | 0,48 | 0,24 |

**Ce que cela veut dire** : en valence, T2 et NRC sont modérément d'accord (r ≈ 0,45-0,6) : deux vues
différentes du même signal, la situation idéale pour l'analyse factorielle. La variante T1 avec négation est
plus proche de T2 que sans négation (indice que la négation aide). En arousal, l'accord est faible
(0,12-0,27) : soit l'un des professeurs mesure mal l'arousal, soit « arousal » ne recouvre pas la même chose
pour un lexique de mots et pour des phrases annotées ; le LLM (T3) servira d'arbitre.

---

## Étape 4c — T3 : LLM open source qui note ~20 000 textes (28/11, 04:43 → 05:15)

**Choix du modèle** : `Qwen/Qwen2.5-7B-Instruct` — licence **Apache-2.0** (non soumis à acceptation, vérifié
via l'API du Hub), bon en français et en anglais, 7,6 G paramètres. En bf16 il faut 15 Go : ne tient pas.
En **4 bits NF4** (bitsandbytes, double quantification, calcul bf16) : **5,17 Go** après chargement.
- Installé dans le venv : `pip install bitsandbytes accelerate` → bitsandbytes 0.50.2, accelerate 1.16.0,
  psutil 7.2.2 ; un essai à blanc (`--dry-run`) a vérifié avant que torch 2.11 ne serait pas touché.
- **bitsandbytes fonctionne sur sm_120** (RTX 5070) : chargement, passes avant, probabilités cohérentes.
- Téléchargement (15,2 Go) : le transfert « xet » du Hub restait bloqué à 0 octet ; relancé avec
  `HF_HUB_DISABLE_XET=1` (HTTP classique) → 22 min.

**Échantillon** : 2 500 textes par chambre et par split (graine fixe) = 20 000 textes, découpés en fenêtres de
256 jetons XLM-R (mêmes morceaux que T2) → **22 504 fenêtres**.

**Prompt** (fixe, en anglais, sauvegardé dans `work/teachers/t3_prompt.json`) — message système :
« You are an expert annotator of emotions in political speech. » ; message utilisateur :
« Rate the VALENCE (resp. AROUSAL) of the following parliamentary speech excerpt on a scale from 1 to 9,
where 1 = very negative / unpleasant (calm / passive), 5 = neutral (moderate), 9 = very positive / pleasant
(excited / agitated). Answer with a single digit only. Excerpt: """…""" »

**Décodage « température 0 » sans génération** : une seule passe avant par (fenêtre, dimension) ; on lit la
distribution du prochain jeton restreinte aux 9 jetons « 1 »…« 9 ». `argmax` = réponse exacte d'un décodage
glouton contraint ; `expect` = Σ k·p(k) (continu, beaucoup moins de bruit d'arrondi). Sorties brutes par
fenêtre : 9 probabilités, masse sur les chiffres, argmax, espérance (`work/teachers/t3_raw.parquet`).
Lots triés par longueur, padding à gauche, budget 12 288 jetons.

**Test sur 256 fenêtres** : masse de probabilité sur les chiffres = 1,000 (le modèle répond toujours par un
chiffre) ; ~25 fenêtres/s par dimension ; pic GPU 9,40 Go. Exemples lus à la main : « Quelle honte ! »
V 1,0 / A 7,3 ; « Très favorable ! » V 9,0 ; « La parole est à M. … » V 5,0 / A 1,7-2,2. Limite : ironie
parfois manquée (« Qu'ils sont obéissants ! » V 8,7).

**Commande**
```bash
tmux new -d -s t3 "$PY scripts/04c_t3_llm.py --n-per-cell 2500 2>&1 | grep --line-buffered -v -E 'Token indices|Loading weights|it/s\]' | tee work/logs/04c_t3_llm.log"
```
**Résultats** (`work/benchmarks/t3_llm.json`, `work/teachers/t3_texts.parquet`)
- Durée : V 941 s, A 952 s, total **31 min 45 s** (~24 fenêtres/s par dimension) ; pic GPU 9,47 Go ;
  masse de probabilité sur les chiffres = 1,000 sur les 22 504 fenêtres.
- Réponses (argmax) très concentrées : V « 5 » pour 58 % des fenêtres (1 : 695, 3 : 1 285, 7 : 2 640,
  8 : 1 594, 9 : 1 537) ; A « 3 » 45 % et « 5 » 35 %. r(argmax, espérance) = 0,93-0,98 → l'espérance garde
  la même information en plus fin ; c'est elle qui sert de T3.

| échantillon | T3-V moy (σ) | T3-A moy (σ) | r(T3,T0) V | r(T3,T1 w128 neg1) V | r(T3,T2) V | r(T3,T0) A | r(T3,T2) A |
|---|---|---|---|---|---|---|---|
| toutes | 0,547 (0,192) | 0,354 (0,166) | 0,28 | 0,39 | 0,52 | 0,24 | 0,53 |
| assemblée | 0,512 (0,197) | 0,365 (0,168) | 0,31 | 0,44 | 0,54 | 0,37 | 0,60 |
| sénat | 0,535 (0,184) | 0,339 (0,144) | 0,35 | 0,56 | 0,59 | 0,28 | 0,63 |
| UK | 0,558 (0,189) | 0,415 (0,149) | 0,19 | 0,20 | 0,45 | 0,14 | 0,50 |
| US | 0,583 (0,188) | 0,295 (0,179) | 0,17 | 0,20 | 0,48 | 0,16 | 0,66 |

**Ce que cela veut dire**
- T2 (phrases annotées par des humains) et T3 (LLM) s'accordent nettement (r ≈ 0,52-0,53, jusqu'à 0,66),
  beaucoup plus que chacun avec NRC : les deux professeurs « contextuels » voient un signal commun que le
  lexique ne capte qu'en partie. En anglais, NRC n'est corrélé qu'à 0,17-0,20 avec le LLM.
- **Échelle** : le LLM disperse 3 fois plus que NRC (σ ≈ 0,19 contre 0,07). Si la cible est faite de notes de
  morceaux par un humain ou un LLM, sa variance est probablement bien plus grande que celle de T0 → la
  soumission 2 (σ 0,156) devrait battre la soumission 1 si le R² est 1−SSE/SST.
- **Arousal** : le LLM met l'arousal bas (moyenne 0,35) ; les formules de procédure (« La parole est à… »)
  sont notées très calmes.

---

## Enchaînement automatique (4d → 4e)
`scripts/run_step4_chain.sh`, lancé dans tmux (`chain`) : attend la fin de T3, puis distillation T3d,
analyse factorielle et pseudo-note C1, puis les deux benchmarks en parallèle (TF-IDF sur CPU, XLM-R sur GPU).
`set -e` : s'arrête à la première erreur. Log global : `work/logs/04_chain.log`.

---

## Étape 4d — Analyse factorielle et pseudo-note combinée C1 (28/11, 05:15 → 05:41)

### 4d1 — Distillation de T3 (T3d) — **22 min 16 s**
**Pourquoi** : le LLM ne note que 20 000 textes, alors que la pseudo-note doit exister pour les 1,24 M textes
de l'élève. T3d = XLM-R-base entraîné à prédire la note du LLM d'une fenêtre (espérances V et A), puis
appliqué partout (fenêtres de 256 jetons, moyenne pondérée). Ce n'était pas dans le plan initial ; c'est la
solution la moins coûteuse (aucun entraînement > 3 min) pour faire entrer le LLM dans la pseudo-note.
**Validation croisée à 5 plis par texte** : chaque texte de l'échantillon reçoit une prédiction d'un modèle
qui ne l'a pas vu (sinon T3d recopierait T3 et sa fiabilité serait gonflée dans l'analyse factorielle).
```bash
$PY scripts/04d1_t3_distill.py --epochs 3 --folds 5 | tee work/logs/04d1_t3_distill.log   # via run_step4_chain.sh
```
- 5 plis × ~112 s + modèle final 141 s (~480 fenêtres/s) ; notation du corpus : train 421 s, test 186 s.
- **R² hors pli de T3d contre T3** (niveau texte) : **V 0,656, A 0,778** (AN 0,60/0,76 ; Sénat 0,68/0,76 ;
  UK 0,55/0,67 ; US 0,78/0,83). Avec seulement 20 000 exemples, XLM-R reproduit bien le LLM.
- Le modèle final n'est pas sauvegardé (plafond de 2 modèles) ; ses prédictions le sont
  (`work/teachers/{train,test}_T3d.parquet`, `t3d_oof.parquet`).

### 4d2 — Analyse factorielle et C1 — **~1 min**
```bash
$PY scripts/04d2_factor.py | tee work/logs/04d2_factor.log
```
Code : `src/factor.py` (`fit_one_factor` sur sklearn `FactorAnalysis`, ψ borné à 0,02, poids de Bartlett
λ/ψ, ρ² = λ²/(λ²+ψ), ρ²(combinaison) = S/(1+S) avec S = Σλ²/ψ), `scripts/04d2_factor.py`.

**1. Meilleure variante NRC** (critère r(NRC,T2)·r(NRC,T3) ∝ λ_NRC², sur les 20 000 textes ;
`work/teachers/nrc_variant_selection.csv`)

| dim | T0 | T1 sent neg0 | T1 sent neg1 | T1 w128 neg0 | T1 w128 neg1 | retenue |
|---|---|---|---|---|---|---|
| V (par1 / par0) | 0,114 | 0,174 / 0,175 | 0,201 / **0,202** | 0,169 / 0,170 | 0,195 / 0,197 | **T1_sent_neg1_par0** |
| A (par1 / par0) | **0,046** | 0,009 / 0,009 | 0,012 / 0,011 | 0,011 / 0,010 | 0,014 / 0,013 | **T0** |

- Valence : T1 bat nettement T0 (0,20 contre 0,11) ; **la négation aide** (+0,03), le découpage en
  phrases ≥ fenêtres de 128 mots, retirer les parenthèses ne change presque rien.
- Arousal : T0 (organisateurs, traduction anglaise) bat toutes les variantes T1 ; l'arousal NRC sur le texte
  français original est quasi inutilisable (r ≈ 0,1 avec T2 et T3).

**2. Analyse A = {NRC*, T2, T3}** (globale, standardisation sur les 4 chambres) — l'analyse demandée

| dim | professeur | λ | ψ | ρ² | poids |
|---|---|---|---|---|---|
| V | T1_sent_neg1_par0 | 0,63 | 0,61 | 0,39 | 0,23 |
| V | T2 (EmoBank) | 0,81 | 0,35 | **0,65** | 0,52 |
| V | T3 (LLM) | 0,64 | 0,59 | 0,41 | 0,24 |
| V | **combinaison** | | | **0,76** | |
| A | T0 | 0,30 | 0,91 | 0,09 | 0,09 |
| A | T2 (EmoBank) | 0,66 | 0,57 | 0,43 | 0,31 |
| A | T3 (LLM) | 0,80 | 0,36 | **0,64** | 0,60 |
| A | **combinaison** | | | **0,72** | |

Avec l'argmax du LLM à la place de l'espérance : ρ²(T3) 0,37 (V) et 0,62 (A) contre 0,41 et 0,64 → l'espérance
est légèrement meilleure, comme attendu.

**Par chambre** (diagnostic ; ρ² des professeurs NRC* / T2 / T3, et ρ² de la combinaison)

| chambre | V : NRC* / T2 / T3 → comb. | A : T0 / T2 / T3 → comb. |
|---|---|---|
| assemblée | 0,41 / 0,62 / 0,48 → 0,76 | 0,16 / 0,41 / 0,87 → 0,88 |
| sénat | 0,53 / 0,61 / 0,58 → 0,80 | 0,08 / 0,41 / 0,97* → 0,97 |
| UK | 0,21 / 0,98* / 0,21 → 0,98 | 0,06 / 0,80 / 0,31 → 0,82 |
| US | 0,33 / 0,79 / 0,29 → 0,82 | 0,06 / 0,98* / 0,45 → 0,98 |

\* **cas de Heywood** : ψ estimé ≤ 0 (borné à 0,02), donc un professeur prend ~97 % du poids. Avec
3 professeurs le modèle est juste identifié (λ₁² = r₁₂·r₁₃/r₂₃) et devient instable dès qu'une corrélation
est faible : les poids par chambre **ne sont pas fiables** et ne sont pas utilisés. Tendances solides :
en France NRC est bien plus utile qu'en anglais (ρ² 0,41-0,53 contre 0,21-0,33) ; pour l'arousal, le LLM
domine en France, EmoBank en anglais.

**3. Analyse B = {NRC*, T2, T3d hors pli}** → poids de C1 (ajustés une fois, `work/artifacts/factor_C1.json`)

| dim | NRC* | T2 | T3d | ρ²(comb.) |
|---|---|---|---|---|
| V | λ 0,62 → poids 0,20 | λ 0,81 → 0,46 | λ 0,75 → 0,33 | 0,79 |
| A | λ 0,28 → 0,05 | λ 0,69 → 0,22 | λ 0,89 → 0,73 | 0,83 |

T3d reçoit un λ **plus élevé** que T3 (0,75 contre 0,64 en V ; 0,89 contre 0,80 en A) : la distillation lisse
le bruit du LLM, mais T3d et T2 sont tous deux des XLM-R lisant le même texte, donc leurs erreurs sont
probablement corrélées → les λ de B sont sans doute **optimistes** (réserve importante).

**4. C1** = score de Bartlett de B, remis à l'échelle « signal du LLM » : C1 = moy(T3) + σ(T3)·λ_T3·F̂.

| test | C1 moy (σ) | hors [0,1] | r(C1,T0) | r(C1,T2) | r(C1,T3d) | r(C1,NRC*) |
|---|---|---|---|---|---|---|
| V toutes | 0,551 (0,147) | 2,5 % | 0,54 | 0,92 | 0,84 | 0,73 |
| A toutes | 0,351 (0,147) | 0,1 % | 0,33 | 0,75 | 0,98 | 0,33 |

Contrôle sur l'échantillon : r(C1, T3) = 0,75 (V) et 0,90 (A) — optimiste, le T3d complet a vu ces textes.

**Ce que cela veut dire**
- La pseudo-note C1 est **très différente de T0** (r = 0,54 en V, 0,33 en A). Le leaderboard dira laquelle
  des deux familles ressemble à la cible : c'est l'information la plus précieuse à obtenir maintenant.
- En V, les trois familles s'accordent raisonnablement (ρ²(comb.) 0,76) ; en A, NRC ne compte presque pas et
  C1 ≈ T3d : si la cible « arousal » est lexicale, C1-A sera mauvais.
- C1 est sur l'échelle du LLM (σ ≈ 0,15, moyenne A 0,35 ≠ 0,46 de NRC) : l'échelle devra être recalée.
- Fichier candidat préparé (**non soumis**) : `work/submissions/sub03_C1_teacher.csv` (C1 du test, borné ;
  V 2,5 % bornées, A 0,1 %), format vérifié OK.

---

## Étape 4e — Benchmark de l'élève sur C1 (28/11, 05:41 → 05:51)

Même protocole qu'à l'étape 3 (holdout de 62 135 textes, mêmes 200 000 textes d'entraînement, 1 époque),
mais XLM-R **en fenêtres de 256 jetons** (option `--windows` ajoutée à `03b_xlmr_benchmark.py` : chaque
fenêtre reçoit la note de son texte à l'entraînement ; prédiction = moyenne pondérée des fenêtres). Modèle
non sauvegardé (`--no-save`, plafond de 2). Lancés en parallèle par `run_step4_chain.sh` :
```bash
$PY scripts/03a_tfidf_ridge.py --sizes 200000 --teacher C1 > work/logs/04e_tfidf_C1.log
$PY scripts/03b_xlmr_benchmark.py --n-train 200000 --max-len 256 --teacher C1 --windows --no-save | tee work/logs/04e_xlmr_C1.log
```

| R² holdout (1−SSE/SST) | V toutes | V AN | V Sénat | V UK | V US | A toutes | A AN | A Sénat | A UK | A US |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + Ridge (200 k) | 0,784 | 0,763 | 0,816 | 0,691 | 0,840 | 0,909 | 0,909 | 0,930 | 0,790 | 0,929 |
| XLM-R fenêtres, 1 époque (200 k) | **0,945** | 0,932 | 0,940 | 0,951 | 0,968 | **0,975** | 0,970 | 0,972 | 0,961 | 0,984 |
| *rappel T4 : TF-IDF / XLM-R* | *0,764 / 0,783* | | | | | *0,745 / 0,745* | | | | |

- XLM-R : 225 275 fenêtres d'entraînement (20,7 M jetons) en **321 s** (703 fenêtres/s), pic GPU 9,05 Go ;
  inférence holdout (69 971 fenêtres) 27 s → 2 275 textes/s. σ préd / σ prof = 0,94-1,05 (pas de
  rétrécissement). TF-IDF : alpha 1, ajustement 235 s.
- Extrapolation (fenêtres, sans troncature) : 1 époque train ≈ **23 min**, train ∪ test ≈ **33 min** ;
  2 époques ≈ 1 h 07 ; inférence du test ≈ 2 min 45 s ; 10 000 lignes ≈ 5 s (GPU).

**Ce que cela veut dire**
- Comme prévu, sur une pseudo-note contextuelle **l'écart XLM-R − TF-IDF se creuse** : +0,16 en V, +0,07 en A
  (contre +0,02 / 0 sur T4). XLM-R est le bon élève pour C1.
- Mais le R² très élevé (0,95-0,98) vient surtout de ce que C1 est composé de **modèles XLM-R** (T2, T3d) :
  l'élève reproduit des professeurs de même architecture. Il mesure la faisabilité de la distillation, pas
  la qualité de C1 face à la vraie cible ; l'élève final ne perdra presque rien par rapport à C1.

---

## Décisions du 28/11 au matin (après l'étape 4)
1. sub01 et sub02 déposés par l'utilisateur. **Ne pas soumettre C1 avant de connaître la métrique.** Deux
   suites préparées : corrélation² → sub03 = C1 tel quel ; R² classique → sub03 = T0 + 0,05 puis calage
   (ȳ, τ², κ) et sub04 = C1 avec m = ȳ, λ = 1.
2. Élève final : on attend les scores ; aucun entraînement de plus de 30 min avant.
3. Candidats alternatifs à C1 (poids probablement biaisés) : C_eq, T2 seul, T3d seul, T1 meilleure variante.
4. Organisation des candidats en familles, registre et `make_submission.py`.
5. Robustesse : masquage de 20 % des variables tabulaires à l'entraînement + indicateur ; `predict.py`
   vérifie et répare le schéma ; tête limitée aux familles A, F, G.
6. Notebook de rendu autonome, généré depuis src/.
7. `work/external/` dans `.gitignore` (NRC jamais publié) ; Qwen conservé.

---

## Étape 5 — Candidats, registre, soumissions, calage (28/11, ~07:00 →)

### 5.1 Registre des candidats (points 3 et 4)
Code : `src/candidates.py` (`register`, `load_candidate`, rendu Markdown), `scripts/05_build_candidates.py`.
Format : `work/candidates/<nom>__{train,test}.parquet` (id, V, A, échelle native non bornée) ; fiche dans
`registry.json`, rendue dans **`work/candidates/REGISTRY.md`** (famille, description, ressources externes,
temps de calcul, moyenne et σ sur le test). Familles : 1 colonnes fournies, 2 lexique par morceaux,
3 pré-entraînés et combinaisons, 4 élève sans pré-entraînement (TF-IDF), 5 élève XLM-R.
```bash
$PY scripts/05_build_candidates.py | tee work/logs/05_build_candidates.log      # 1 s
```
Candidats : T0, T4 (fam. 1) ; T1best (fam. 2 : V = sent_neg1_par0, A = w128_neg1_par1) ; T2, T3d, C1, **C_eq**
(fam. 3). **C_eq** = moyenne simple des trois professeurs standardisés (NRC* = T1best en V, T0 en A ; T2 ;
T3d), standardisation ajustée sur le train (`work/artifacts/c_eq.json`), remise à la moyenne et au σ de C1
sur le train. Pourquoi : aucune estimation de poids, donc pas sensible au biais T2/T3d de l'analyse
factorielle.

Corrélations entre candidats sur le test :

| V | T0 | T4 | T1best | T2 | T3d | C1 | C_eq |
|---|---|---|---|---|---|---|---|
| T0 | 1 | 0,98 | 0,65 | 0,44 | 0,37 | 0,54 | 0,58 |
| T1best | | | 1 | 0,54 | 0,52 | 0,73 | 0,82 |
| T2 | | | | 1 | 0,62 | 0,92 | 0,86 |
| T3d | | | | | 1 | 0,84 | 0,84 |
| C1 | | | | | | 1 | **0,99** |

| A | T0 | T4 | T1best | T2 | T3d | C1 | C_eq |
|---|---|---|---|---|---|---|---|
| T0 | 1 | 0,97 | 0,45 | 0,21 | 0,27 | 0,33 | 0,64 |
| T1best | | | 1 | 0,13 | 0,10 | 0,14 | 0,30 |
| T2 | | | | 1 | 0,60 | 0,75 | 0,81 |
| T3d | | | | | 1 | 0,98 | 0,82 |
| C1 | | | | | | 1 | **0,91** |

→ En valence, C_eq ≈ C1 (0,99) : le choix des poids importe peu. En arousal, C_eq redonne du poids à T0
(r 0,64 contre 0,33) : c'est là que C1 et C_eq diffèrent vraiment.

**Candidat famille 4** : `scripts/05b_tfidf_candidate.py` — TF-IDF + Ridge (alpha 1) entraîné sur C1
(400 000 textes hors holdout), appliqué à tout le corpus en parallèle ; vectoriseurs et Ridge sauvegardés
(`work/artifacts/tfidf_C1.joblib`).
```bash
tmux new -d -s tfidfcand "$PY scripts/05b_tfidf_candidate.py --teacher C1 --n-train 400000 --workers 10 2>&1 | tee work/logs/05b_tfidf_candidate.log"
```
Résultat : ajustement 543 s (400 000 textes, 562 008 variables), application aux 1 242 708 textes 187 s
(10 processus), total **739 s** ; R² holdout contre C1 : **V 0,804, A 0,917** (US 0,854 / 0,935). Enregistré
comme `tfidf_C1` (famille 4). Famille 5 (élève XLM-R) : vide tant que l'élève final n'est pas entraîné.

### 5.2 Fabrication des soumissions : `scripts/make_submission.py`
`--V <cand> --A <cand>` (une colonne peut venir d'un autre candidat que l'autre), `--m_V/--lambda_V/--delta_V`
(idem A) : p = m + λ·(u − ū), m par défaut = ū, λ = 1, delta ajouté à m. Bornage [0,1], réalignement sur
les id du gabarit, **validation complète du format** (échec sinon), fiche JSON à côté du CSV (paramètres,
moyenne, variance, pente sur T0, part bornée).
```bash
$PY scripts/make_submission.py --V C1 --A C1 --name sub03a_corr2__C1
$PY scripts/make_submission.py --V T0 --A T0 --delta_V 0.05 --delta_A 0.05 --name sub03b_R2__T0_plus0.05
```
| fichier | pour quel cas | V moy (σ) | A moy (σ) |
|---|---|---|---|
| `sub03a_corr2__C1.csv` | métrique = corrélation² | 0,5495 (0,1405) | 0,3514 (0,1472) |
| `sub03b_R2__T0_plus0.05.csv` | métrique = R² classique | 0,6140 (0,0737) | 0,5093 (0,0565) |
L'ancien `sub03_C1_teacher.csv` (identique à sub03a) a été supprimé pour éviter la confusion.
sub03b : T0 + 0,05 borné à [0,1] → min 0,05 ; les rares T0 > 0,95 sont bornés à 1 (moyenne exacte prise en
compte par le calage).

### 5.3 Calage : `src/calibration.py` (classe `Calibrator`) et `scripts/calibrate.py`
Pour toute soumission p : R·τ² = 2·cov(y, p) − var(p) − (p̄ − ȳ)². Avec sub01 (T0), sub02 (m₀ + 2,5·(T0 − m₀))
et sub03 (T0 + 0,05) : trois équations pour (ȳ, τ², κ = cov(y, T0)).
**Forme fermée** (sans bornage) : avec D = R₁ − R₃, c = (2,5·R₁ − R₂)/1,5, x = τ² :
D²x² + (4δ²c − 2Dδ²)x + δ²(δ² − 4·2,5·v₁) = 0 (une seule racine positive), a = (Dx − δ²)/(2δ),
ȳ = m₀ − a, κ = (R₁x + v₁ + a²)/2.
**Raffinement numérique** : mêmes équations avec les moyennes et variances **exactes des fichiers** (bornage
compris) et cov(y, p_k) ≈ β_k·κ (β_k = pente de p_k sur T0) ; moindres carrés depuis la forme fermée.
**Règle corrélation²** : si |R(sub01) − R(sub02)| < 0,002 → le score est une corrélation² (le bornage seul ne
change la corrélation que de quelques 10⁻⁴) → soumettre sub03a.
`calibrate.py` affiche aussi la sensibilité à l'arrondi des scores (± 0,5·10⁻⁴), le λ optimal et le R²
maximal atteignable avec T0, écrit `work/artifacts/calibration.json` et la commande de sub04 ; `--extra` donne,
pour toute autre soumission notée, cov(y, u), le λ optimal et le R² atteignable.
```bash
$PY scripts/calibrate.py --sub01 RV RA --sub02 RV RA --sub03 RV RA       # dès que les scores sont connus
```
**Validation sur cible synthétique** (`scripts/test_calibrate.py`, log `work/logs/test_calibrate.log`) :
y = a + b·(C1 − moy) + bruit, borné ; scores arrondis à 4 décimales ; 6 cas (V et A × 3 cibles).
Numérique : erreur sur ȳ ≤ **0,005**, sur τ ≤ 3 % ; forme fermée seule : erreur jusqu'à 0,02 sur ȳ (biais
dû au bornage de sub02) → on retient la solution numérique.

### 5.4 `.gitignore` (point 7)
`work/external/` (NRC : redistribution interdite), données, parquet, modèles, cache HF, logs, soumissions,
venv. (Le dossier n'est pas un dépôt git ; le fichier protège un futur `git init`.)

### 5.5 Classes et notebook de rendu (point 6)
**Une seule source** : les classes demandées vivent dans `src/` et sont recopiées dans le notebook.
- `DataLoader` (`src/data.py`) : convert(), train()/test() par colonnes, pool(professeur).
- `Teacher` + `T0Teacher`, `T1Teacher`, `T2Teacher`, `T3Teacher`, `T4Teacher` (`src/teachers.py`) : interface
  `score(df)` → (id, V, A), `cached(split)` ; T2Teacher.fit (EmoBank) et T3Teacher.rate/distill (LLM + T3d)
  reprennent la logique des scripts 04b, 04c, 04d1 ; fonctions du LLM déplacées dans `src/llm.py`.
- `FactorCombiner` (`src/factor.py`) ; `Calibrator` (`src/calibration.py`) ; `SubmissionWriter`
  (`src/submission.py`) ; `Student` (`src/student.py`) et `StudentPipeline`, `TabularFeatures`,
  `predict_file` (`src/student_pipeline.py`).
- `src/config.py` trouve la racine sans `__file__` (notebook) : variable HICK_ROOT, sinon premier dossier
  parent contenant `work/` et `y_test_zero.csv`.

`scripts/build_notebook.py` écrit `notebooks/hickathon7_pipeline.ipynb` : introduction (méthode, ressources à
citer), section 1 paramètres (**RETRAIN = False**, DEVICE), **section 2 = code des 14 modules de src/**
recopié dans l'ordre des dépendances, sans imports relatifs ni `from __future__` (aucun import de src/),
puis sections 3 données, 4 professeurs, 5 combinaison (reproduit C1 : **écart max 6·10⁻⁸**), 6 élève,
7 calage (démonstration sur cible synthétique + vérification de toutes les soumissions), 8 **contrôle du code**
(10 000 lignes, temps affiché ; puis même fichier réduit à `clean_text` → mode texte seul).
Paquets ajoutés au venv (essai à blanc d'abord, torch inchangé) : nbformat 5.11, nbclient 0.11, ipykernel 7.4 ;
noyau `hackathon-hi` enregistré **dans le venv** (`hackathon-hi/share/jupyter/kernels/`).
```bash
$PY scripts/build_notebook.py --execute     # = Restart & Run All ; échoue à la première erreur
```
Résultat : **exécuté sans erreur en 45 s** (44 cellules). Contrôle : 10 000 lignes en 14 s sur GPU (dont
4,7 s de chargement du modèle).

### 5.6 Robustesse et contrôle du code (point 5)
- `src/student.py` : la tête reçoit [moyenne 768 ‖ 14 variables standardisées ‖ indicateur « absentes »] ;
  `TrainConfig.tab_mask_prob = 0,2` : à chaque lot, 20 % des exemples ont leurs variables mises à 0 et
  l'indicateur à 1 ; `predict` sans variables = régime texte seul. Les modèles sans variables (T2, T3d,
  benchmarks) sont inchangés (pas d'indicateur quand n_tab = 0).
- `TabularFeatures.select` : 104 variables autorisées (familles A, F, G ; jamais nrc_*/ctx_* ; doublon
  retiré) → 14 retenues par |corrélation| avec C1 sur 100 000 textes, en écartant |r| > 0,8 entre elles :
  period_density, exclamation_present, en_polite_address_density, exclamation_density,
  native_negations_density, uppercase_word_fraction, native_titlecase_word_fraction, en_negation_density,
  mean_words_per_sentence, type_token_ratio, en_pronoun_we_density, en_negation_first_third,
  parenthesis_density, native_third_person_density.
- `check_schema` : `clean_text` absent → `text` ; `id` absent → créé (0…n−1) ; `source` absente → "inconnue" ;
  variable tabulaire absente → texte seul pour tout le fichier ; NaN dans une ligne → texte seul pour cette
  ligne ; chaque cas est signalé. `predict.py` (racine) : CLI fine au-dessus de `predict_file`,
  `HF_HUB_OFFLINE=1` (aucun accès réseau au contrôle).
- **Élève d'essai** (`scripts/06_train_student.py --teacher C1 --n-train 60000 --epochs 1 --n-holdout-eval 20000`,
  129 s, log `work/logs/06_student_dev.log`) — pour tester predict.py et le notebook ; **ce n'est pas
  l'élève final**. Il remplace `work/models/bench_xlmr_T4` (supprimé : sans usage depuis l'abandon de T4,
  résultats conservés dans `work/benchmarks/xlmr_T4_200000.json`) → toujours 2 modèles : `t2_emobank`,
  `student`. R² holdout (20 000 textes) contre C1 : avec variables V 0,922 / A 0,953 ; **texte seul V 0,921 /
  A 0,950** (le masquage fonctionne ; les variables apportent peu face à C1).
- Tests de `predict.py` sur `sample_x_test.csv` (10 000 lignes) :

| cas | résultat |
|---|---|
| normal, GPU | 10,3 s (chargement 3,3 s, 11 203 fenêtres) |
| normal, **CPU** (`CUDA_VISIBLE_DEVICES=`) | **431 s** (TF-IDF tournait en parallèle) ; r(CPU, GPU) = 0,99998, écart moyen 0,0005 |
| `clean_text` seul (sans id, source, variables) | id créés, source « inconnue », texte seul signalé ; 10,1 s |
| sans id ni source | id créés, source « inconnue » ; 10,1 s |
| 100 NaN dans `period_density` | 100 lignes en texte seul, signalé ; 10,1 s |

---

# PARTIE II — Rendu PROPRE (règles confirmées le 28/11 par les organisateurs et le coach)

## Étape 6 — Nouvelles règles et nettoyage (28/11, ~08:30)

**Règles** (détail dans CLAUDE.md) : (1) **aucun modèle pré-entraîné** (ni XLM-R, ni Qwen, ni embeddings ou
tokenizer pré-entraînés), seuls des modèles entraînés de zéro ; (2) données externes annotées par des humains
autorisées, à citer avec leur licence ; (3) `x_test_final` sert **uniquement à l'inférence** : tout ce qui
s'apprend ou se règle (vocabulaire TF-IDF, standardisations, ACP, analyse factorielle, élèves, holdout) se fait
sur le train ; seuls le centrage des soumissions et `calibrate.py` utilisent les moyennes du test ;
(4) Colab et nos GPU autorisés ; (5) jour J : prétraitement + prédiction seulement ; (6) soumission déposée
sur HFactory par l'utilisateur ; (7) `sample_x_test.csv` n'est pas officiel, `predict.py` doit accepter tout
fichier au bon format.

**Conséquences et actions.**
- EXCLUS du rendu (marqués **EXCLU** dans `work/candidates/REGISTRY.md`, chiffres gardés ci-dessus comme
  historique) : T2 (XLM-R/EmoBank), T3 (Qwen), T3d, C1, C_eq, tfidf_C1 (appris sur C1), élève XLM-R.
  `src/candidates.py` : champ `status` (PROPRE/EXCLU), `set_status`, `list_candidates()` ne renvoie que les
  PROPRES par défaut.
- Supprimés de `work/` : cache Hugging Face (XLM-R + Qwen, **16 Go**), `models/t2_emobank` et `models/student`
  (2 × 1,1 Go), `artifacts/tfidf_C1.joblib`. Disque : 61 → **79 Go libres**.
- Code dépendant de XLM-R/Qwen déplacé dans `archive/excluded_pretrained/` (README) : `llm.py`, `student.py`,
  `student_pipeline.py` et `chunking.py` (fenêtres de jetons XLM-R), ancienne version de `teachers.py`,
  scripts 03b, 04b, 04c, 04d1, 04d2, 05, 05b, 06. Ni `src/`, ni le notebook, ni `predict.py` n'importent
  `transformers` ou `torch` ; plus de cache Hugging Face dans `src/config.py`.
- `sub03a_corr2__C1` déplacé dans `work/submissions/EXCLU_NE_PAS_DEPOSER/`.
- **Holdout refait sur le train seul** (`src/split.py` → `work/artifacts/holdout_train_ids.npy` ; l'ancien
  `holdout_ids.npy`, tiré dans train ∪ test, n'est plus utilisé). T4 était déjà ajustée sur le train ;
  T1 est un calcul fixe ; rien d'autre de PROPRE n'avait été ajusté sur le test.
- T1best : variante **fixée a priori** à `sent_neg1_par0` (phrases, négation, sans parenthèses) pour V **et**
  pour A (avant : A = `w128_neg1_par1`, choisi avec des professeurs pré-entraînés).

### Constat important : train et test sont séparés par texte distinct
En comparant les corrélations avec T0, le français était nettement plus corrélé sur le test que sur le train
(T1best-V : Assemblée 0,42 → 0,59). Vérification :
- **0 % des textes du test n'apparaît mot pour mot dans le train**, dans les 4 chambres, alors que 24-38 %
  des textes français sont des doublons. « Quel est l'avis du Gouvernement ? » (×21 190) et « Quel est l'avis
  de la commission ? » (×16 819) ne sont que dans le train ; « Très bien ! » (×8 185), « Eh oui ! » (×2 512),
  « Défavorable. » (×1 710) que dans le test. Les organisateurs ont donc découpé par texte distinct.
- Conséquence : le test FR a plus de textes très courts (≤ 3 mots : 14-15 % contre 9,5-10 %), des
  interjections au contenu émotionnel net, d'où σ(T0) plus grand (Assemblée 0,092 contre 0,078) et des
  corrélations plus fortes. **Pour les textes de ≥ 10 mots, la corrélation est identique** (0,413 test /
  0,418 train) : les professeurs se comportent pareil, c'est la composition qui change.
- **Le holdout imite ce découpage** : 5 % des textes *distincts* du train, toutes leurs occurrences au holdout
  (55 733 lignes, 35 066 textes distincts, 0 recouvrement avec le reste du train). Sinon un élève qui
  mémorise les formules répétées paraîtrait meilleur au holdout qu'au test. Un seul groupe pèse lourd
  (« Quel est l'avis de la commission ? », 16 819 lignes) : les R² sont donc rapportés sur les lignes **et**
  sur une ligne par texte distinct.

## Étape 7 — Professeurs PROPRES T5, T6, T2_clean (28/11, 08:50 → 08:58) — **7 min** (`scripts/07_clean_teachers.py`)

**Ressources téléchargées** (dans `work/external/`, exclu par `.gitignore`, README de licence dans chaque dossier) :
- **Warriner, Kuperman & Brysbaert (2013)**, Behavior Research Methods 45, 1191-1207 : 13 915 lemmes anglais
  notés V/A/D (1-9) par ~1 800 personnes ; matériel supplémentaire Springer (ESM 1). Licence : données de
  recherche, citation obligatoire, pas de licence de redistribution explicite → traitées comme NRC (non
  redistribuées). 13 786 mots simples gardés ; (x−1)/8.
- **Normes françaises natives** (recherche dans NORARE/CLDF, Springer, OSF) :
  **FAN** — Monnier & Syssau (2014), BRM 46, 1128-1137 : 1 031 mots, V et A sur 1-9 (469 jeunes adultes) ;
  **Bonin, Méot & Bugaiska (2018)**, BRM 50, 2366-2387 : 1 659 mots, concrétude, V et A sur 1-5.
  Même statut de licence. Non retenues : Gilet et al. 2012 (FEEL, 835 adjectifs, aucun fichier accessible),
  Syssau & Monnier 2009 et FANchild (notes d'enfants), FEEL/Abdaoui 2017 (traduction de NRC EmoLex : pas natif).
  NORARE ne contient que les sous-ensembles reliés à Concepticon : fichiers originaux pris chez l'éditeur.
- Fusion FR (`src/lexicon.load_fr_norms`) : 557 mots communs ; accord **V r = 0,86** mais **A r = 0,28**
  (les deux études ne mesurent pas la même « activation »). Bonin est ramené sur l'échelle de FAN par
  régression sur les mots communs, puis moyenne → **2 102 mots**, (x−1)/8. Bonin a aussi noté des mots-outils
  (« de », « la », « pour », valeurs proches du neutre) : la couverture française de T6 (52 %) dépasse
  celle de NRC traduit (42 %), mais une bonne part est faite de mots neutres.

**Calcul** (`src/teachers.py` : `LexiconTeacher`/`T5Teacher`/`T6Teacher`, `src/lexicon.score_text_single`) :
même découpage que T1best (phrases, négation 3 mots, sans parenthèses), poids = nombre de mots du morceau ;
différence voulue : un morceau sans mot reconnu n'entre pas dans la moyenne et un texte sans aucun mot
reconnu vaut **NaN** (professeur absent) au lieu de 0,5. Repli morphologique pour les lemmes de Warriner
(pluriels, -ed, -ing, -ly, -ies). T5 : 6 s (train) ; T6 : 3 s.

**T2_clean** (`T2CleanTeacher`) : TF-IDF mots 1-2 + caractères 2-5 (200 000) + Ridge, **de zéro** sur
EmoBank (V, A → (v−1)/4) ; alpha choisi sur la partie dev (3 pour V et A), réajusté sur train + dev
(9 061 phrases). **R² sur le test EmoBank (1 000 phrases) : V 0,312 (r 0,57), A 0,162 (r 0,41)** (XLM-R
faisait 0,549 / 0,262). Appliqué phrase par phrase aux textes anglais, moyenne pondérée par le nombre de mots :
285 s (train), 120 s (test). `work/artifacts/t2_clean.joblib`.

**Résultats** (`work/teachers/clean_teachers_summary.csv`) — corrélation avec T0 :

| chambre | professeur | train V | train A | test V | test A | présent | couverture |
|---|---|---|---|---|---|---|---|
| assemblee | T1best | 0,418 | 0,220 | 0,585 | 0,267 | 100 % | 42 % |
| assemblee | T6 | 0,300 | 0,153 | 0,474 | 0,056 | 96 % | 51 % |
| senat | T1best | 0,393 | 0,155 | 0,634 | 0,250 | 100 % | 44 % |
| senat | T6 | 0,324 | 0,119 | 0,520 | −0,026 | 96 % | 52 % |
| uk_commons | T1best | 0,832 | 0,869 | 0,869 | 0,863 | 100 % | 76 % |
| uk_commons | T5 | 0,653 | 0,457 | 0,622 | 0,417 | 99 % | 43 % |
| uk_commons | T2_clean | 0,539 | 0,162 | 0,499 | 0,100 | 100 % | — |
| us_congress | T1best | 0,852 | 0,857 | 0,849 | 0,857 | 100 % | 67 % |
| us_congress | T5 | 0,628 | 0,498 | 0,636 | 0,503 | 100 % | 40 % |
| us_congress | T2_clean | 0,425 | 0,060 | 0,436 | 0,061 | 100 % | — |

Lecture : en anglais, T5 est un second lexique humain solide (r ≈ 0,63 en V, 0,46-0,50 en A avec T0) ;
T2_clean apporte du signal en V (r ≈ 0,45-0,54) mais presque rien en A. En français, T6 suit T0 en V mais
pas en A (accord FAN/Bonin déjà faible en A). Les écarts train/test du français viennent de la composition
(voir le constat de l'étape 6), pas des professeurs.

## Étape 8 — Combinaison PROPRE sur le train : C_clean et C_eq_clean (28/11, 09:00 → 09:13) — **11 min** (`scripts/08_combine_clean.py`)

**Méthode** (`src/factor.py`, `AnchoredFactorCombiner`) : modèle à un facteur **en unités brutes, ancré sur
T0** (b_T0 = 1 : F est la partie « signal » de T0, sur son échelle), par langue :
- anglais {T0, T5, T2_clean} : juste identifié ; forme fermée var(F) = c01·c02/c12, b_j = c12/c0k
  (identique à sklearn FactorAnalysis à 1e-3 près, vérifié) ;
- français {T0, T6} : 2 indicateurs → hypothèse d'identification **ψ_T0 (variance d'erreur de T0) identique
  en français et en anglais**, car T0 est calculé par les organisateurs de la même façon partout ;
- score de Bartlett sur les professeurs **présents** seulement : un NaN sort des deux sommes, les poids sont
  recalculés ligne à ligne ; sortie sur l'échelle de T0. Ajusté sur le train, sauvegardé
  (`work/artifacts/c_clean.json`), appliqué au test. Représentant NRC unique : **T0** (ancre présente partout,
  calcul identique dans les 4 chambres).
- `EqualCombiner` → **C_eq_clean** : moyenne des professeurs standardisés présents (par langue), échelle de T0.

**Résultats (train)** :

| dim/langue | professeurs | ρ² | part dans F̂ | ρ² combiné |
|---|---|---|---|---|
| V / en | T0, T5, T2_clean | 0,578 / 0,698 / 0,386 | 0,32 / 0,54 / 0,15 | **0,811** |
| V / fr | T0, T6 | 0,799 / 0,121 | 0,97 / 0,03 | 0,804 |
| A / en | T0, T5, T2_clean | 0,259 / **0,890** / 0,041 | 0,04 / **0,95** / 0,01 | 0,895 |
| A / fr | T0, T6 | 0,792 / 0,024 | 0,99 / 0,01 | 0,793 |

Contrôles :
- 4 professeurs en anglais {T0, T1best, T5, T2_clean} : ρ²(T1best) = 0,96 en V — T0 et T1best partagent le
  même lexique NRC, leurs erreurs communes passent dans le « facteur » ; d'où **un seul** représentant NRC.
- Ancre T1best au lieu de T0 : ρ² combiné V 0,86 (en) / 0,93 (fr), A 0,72 / 0,80 (rapporté, non retenu).
- **Contrôle sur le test, sans rien réajuster** (fiabilités recalculées par chambre à titre de diagnostic) :
  - **V stable** : uk 0,57 / 0,68 / 0,44 (train 0,58 / 0,70 / 0,39), us 0,57 / 0,71 / 0,34 ; distributions de
    C_clean identiques train/test en anglais (moyenne 0,573 ; σ 0,039-0,041).
  - **A anglais instable** : par chambre, ρ²(T5) recalculé = 1,40 (us, train), 1,32 (us, test), 1,01 (uk,
    test) > 1 : cas de Heywood. Cause : T2_clean-A n'a presque pas de signal (r ≈ 0,06-0,16 avec les
    autres), le modèle juste identifié divise par une petite covariance. La combinaison par langue (déjà
    faite) n'y change rien. **C_clean-A en anglais ≈ T5 (Warriner) seul** (r(C_clean, T0) = 0,51-0,58).
  - Français : C_clean ≈ T0 (r = 0,997-0,999) ; σ test plus grand (0,093 contre 0,078 en V) = composition.
- r(C_clean, C_eq_clean) : V 0,905 (train) / 0,921 (test) ; A 0,786 / 0,732.

**Conséquence pour les soumissions** : en valence, C_clean est un vrai mélange de 3 sources (bon candidat).
En arousal, C_clean revient à « Warriner en anglais, T0 en français » : c'est un pari ; le leaderboard
(κ de C_clean contre celui de T0) tranchera. Candidats enregistrés : `C_clean`, `C_eq_clean` (famille 3),
`T1best` (famille 2, variante sent_neg1_par0 pour V et A). Soumission prête :
`work/submissions/sub03a_corr2__C_clean.csv` (cas corrélation²).

## Étape 9 — Élève PROPRE tfidf_Cclean (28/11, 09:16 → 09:53) — **36,5 min** (`scripts/09_tfidf_student.py`)

**Ce qui a été fait.** `src/tfidf_student.py` (`TfidfStudent`) : TF-IDF mots 1-2 (jetons = mots + « ! ? … »,
300 000, min_df 3) + caractères 2-5 dans les mots (300 000, min_df 5), tf sous-linéaire, float32, creux ;
+ 14 variables tabulaires (familles A, F, G ; ni nrc_* ni ctx_*) standardisées + indicateur « absentes »,
**masquées sur 20 % des exemples** (`src/tabular.py`, `mask_rows`) ; Ridge multi-sortie, lsqr, alpha 1.
Vocabulaire, standardisation et poids appris sur le **train hors holdout** (814 163 textes) ; cible C_clean.
Variables retenues (|r| avec C_clean sur 100 000 textes du train) : en_thanks_density, mean_word_length,
native_nonascii_character_fraction, period_density, native_punctuation_entropy, en_polite_address_density,
max_word_length, type_token_ratio, en_negation_density, native_question_sentence_fraction,
native_titlecase_word_fraction, quotation_density, en_future_density, question_density.

**Essai réduit d'abord** (50 000 textes, 102 s, 40 M non-nuls) : R² holdout V 0,561 / A 0,597 ;
10 000 lignes en 6,4 s (CPU) ; modèle 5,4 Mo. Puis l'entraînement complet (tmux `s9`,
`work/logs/09_tfidf_full.log`).

**Durée : 36,5 min au total** (vectorisation + Ridge 33,7 min, application à 1,24 M textes et contrôles
le reste), **au-delà du seuil de 30 min** : l'estimation de départ (≈ 25 min, d'après 400 000 textes en
12 min à l'étape 5) était trop optimiste (lsqr croît plus vite que linéairement en nombre de non-nuls). Le
calcul a été laissé finir plutôt qu'interrompu. **Pic de RAM 24,7 Go** → sur Colab gratuit (~12 Go), limiter à
≈ 300 000 textes (`N_TRAIN_STUDENT`).

**R² holdout contre C_clean** (55 733 lignes / 35 066 textes distincts, jamais vus) :

| chambre | lignes V | lignes A | distincts V | distincts A | texte seul (lignes) V / A |
|---|---|---|---|---|---|
| **TOUTES** | **0,691** | **0,685** | 0,649 | 0,519 | 0,686 / 0,683 |
| assemblee | 0,561 | 0,677 | 0,523 | 0,467 | 0,554 / 0,676 |
| senat | 0,625 | 0,688 | 0,553 | 0,489 | 0,619 / 0,684 |
| uk_commons | 0,795 | 0,601 | 0,789 | 0,621 | 0,788 / 0,600 |
| us_congress | 0,854 | 0,804 | 0,844 | 0,772 | 0,847 / 0,801 |

Lecture : l'élève reproduit bien la pseudo-note en anglais (0,79-0,85 en V), moins en français (0,56-0,63) :
textes courts, et C_clean-FR ≈ T0 = NRC sur une traduction anglaise que l'élève ne voit pas. Le mode texte
seul ne perd que 0,002-0,007. **Contrôle du code : 10 000 lignes en 7,7 s sur CPU** (dont 2,3 s de
chargement), modèle **10,6 Mo**. Candidat `tfidf_Cclean` (famille 4) ; modèle `work/models/student_tfidf/`.

## Étape 10 — Petit réseau entraîné de zéro : CNN de caractères (28/11, 09:25 → 09:52) (`scripts/10_charcnn_student.py`)

`src/char_cnn.py` (`CharCNNStudent`) : vocabulaire des 400 caractères les plus fréquents du train ; plongement
64 → 4 blocs résiduels conv1d (noyau 5, dilatations 1-2-4-8, 256 canaux, GELU, LayerNorm) → moyenne et maximum
masqués → [‖ 14 variables + indicateur] → MLP → (V, A) ; 1,49 M paramètres. Fenêtres de 512 caractères
coupées aux espaces, moyenne pondérée par la taille ; AdamW + OneCycle (2e-3), 2 époques, bf16 sur la 5070
(fp16 + GradScaler prévu pour une T4 de Colab), masquage 20 % des variables par lot. Sauvegarde `model.pt` +
`meta.json` (torch.save ; aucun fichier Hugging Face).

- Essai 100 000 textes : R² holdout V 0,21 / A 0,00 ; diagnostic (pas de bogue : mêmes sorties en mode train
  et eval, padding sans effet) : avec peu de données le CNN ne réapprend pas l'identité des mots, alors que la
  pseudo-note est une moyenne de notes de mots — presque linéaire dans les fréquences de mots, ce que le
  TF-IDF fait directement.
- **Train complet** (814 163 textes → 1 225 367 fenêtres ; 2 × 3,5 min ; 10,6 min en tout ; pic 7,4 Go) :
  R² holdout **V 0,574 / A 0,568** (distincts 0,533 / 0,359 ; texte seul 0,545 / 0,561). 10 000 lignes :
  **1,3 s sur GPU, 35 s sur CPU** ; modèle 5,7 Mo. Candidat `cnn_Cclean` (famille 5).
- Mélange avec le TF-IDF sur le holdout : 0,8·TF-IDF + 0,2·CNN = V 0,700 / A 0,696 (+0,009 / +0,011 ;
  r(TF-IDF, CNN) = 0,84). Gain faible : **l'élève du contrôle reste le TF-IDF** (CPU, simple, le meilleur
  seul). Pistes si le temps le permet : plus d'époques, CNN de mots appris de zéro.
- `src/student_pipeline.load_student` reconnaît le type d'élève aux fichiers (`model.joblib` ou `model.pt`) ;
  `predict.py --model work/models/student_cnn` utilise le CNN.

## Étape 11 — predict.py, notebook, calage, rendu (28/11, 09:30 → 10:00)

- **`predict.py`** (élève TF-IDF, aucun import de transformers/torch) — tests sur `sample_x_test.csv`
  (10 000 lignes ; NB : ses id vont de 31 à 869 721, ce sont des lignes du **train** — fichier de répétition) :

| cas | résultat |
|---|---|
| normal (`--device auto`) | 8,0 s sur CPU ; 0 valeur manquante ; min 0,078, max 0,966 |
| `clean_text` seul | id créés, source « inconnue », 14 variables absentes → texte seul signalé ; r(texte seul, normal) = 0,997 (V) / 0,999 (A) |
| sans id ni source | id créés, source « inconnue » signalés |
| 100 NaN dans `period_density` | 100 lignes en texte seul, signalé |
| colonne `text` au lieu de `clean_text` | `text` utilisée, signalé |
| `--model work/models/student_cnn` | 3,7 s sur GPU |

- **Calage** : `scripts/calibrate.py` passe à C_clean (commande de sub04 : `--V C_clean --A C_clean`) ;
  `test_calibrate.py` refait avec une cible synthétique liée à C_clean : erreur max sur ȳ **0,0007**.
  Nouveau : `src/calibration.blend_weights` + `scripts/blend.py` (w* = Σ⁻¹κ par cible, κ_k déduit du score de
  chaque candidat soumis avec m = ȳ, λ = 1) ; validé sur cible synthétique (κ retrouvé exactement, R² attendu
  0,6544 = R² réel).
- **Soumissions prêtes** (format vérifié) : sub01, sub02 (déposées), `sub03a_corr2__C_clean` (si corrélation²),
  `sub03b_R2__T0_plus0.05` (si R² classique). L'ancienne sub03a (C1) est dans `EXCLU_NE_PAS_DEPOSER/`.
- **Notebook** `notebooks/hickathon7_pipeline.ipynb` (48 cellules, `scripts/build_notebook.py`) : Section 1
  configuration (RETRAIN, RESUME, DEVICE, SEED, N_TRAIN_STUDENT, CONTROL_INPUT ; détection de Colab, montage
  de Drive, `HICK_ROOT`) ; Section 2 : 15 modules de `src/` recopiés (aucun import de `src/`, ni de
  transformers ; torch importé seulement si le CNN est chargé) ; Sections 3-8 avec tableaux et 2 figures
  (corrélations avec T0 par chambre ; histogrammes de C_clean train/test par chambre). « Restart & Run All »
  avec RETRAIN = False : **sans erreur, 22 s** ; recalcule C_clean à 5·10⁻⁸ près ; contrôle 10 000 lignes 7,4 s.
- **requirements.txt** : versions exactes du venv (Python 3.11.2 ; numpy 2.4.6, pandas 3.1.1, pyarrow 26.0.1,
  scipy 1.17.1, scikit-learn 1.9.1, joblib 1.6.0, openpyxl 3.1.5, matplotlib 3.11.2 installé ce jour).
- **Dossier de rendu** (`scripts/make_rendu.py` → `rendu/`, exclu de git) : notebook, predict.py, src/,
  requirements.txt, README, élèves TF-IDF et CNN, artefacts légers → **19,6 Mo** ; aucun lexique ni donnée ;
  `rendu/predict.py` testé seul : prédictions identiques (écart 0,0).
- **Colab** : je n'ai pas d'accès à Colab ; le chemin RETRAIN = True est simulé sur la VM dans un dossier isolé
  (parquet + ressources externes seulement, comme un Drive neuf) — voir ci-dessous.

### 11.1 Simulation du parcours Colab (RETRAIN = True) sur la VM — **659 s**, sans erreur
Commande : `scripts/build_notebook.py --execute --retrain --n-train 50000 --root <scratchpad>/colab_sim --out
<scratchpad>/colab_sim/notebook_retrain_50k.ipynb` (log `work/logs/notebook_retrain_50k.log`). Le dossier
`colab_sim` ne contient que ce qu'on mettrait sur un Drive neuf : `work/train.parquet`, `work/test.parquet`,
`work/external/`, `y_test_zero.csv`, `Features_dictionary_EN_FR.xlsx`, `sample_x_test.csv`. Le notebook de
rendu n'est pas modifié (seule la copie exécutée change la cellule de configuration).
- Tout est recalculé depuis le parquet : T4 (ACP), T1 (8 variantes), T5, T6, T2_clean (EmoBank), C_clean,
  C_eq_clean, holdout, élève TF-IDF (50 000 textes), candidats, soumissions de calage.
- **Reproductibilité** : T0, T1best, C_clean, C_eq_clean identiques à ceux de la VM (écart 0,0) ; holdout
  identique ; R² holdout de l'élève 50 000 = V 0,5605 / A 0,5968 (identique à l'essai de l'étape 9) ;
  soumissions recréées identiques à 1e-7 (arrondi %.7f).
- Ce qui n'est **pas** testé : le montage de Drive et la RAM d'une session Colab. À faire par l'utilisateur :
  `N_TRAIN_STUDENT = 50_000` d'abord (noter temps et RAM ici), puis 300 000 (Colab gratuit) ou 0.
- Ensuite : notebook de rendu réexécuté (RETRAIN = False, **22 s**, sans erreur) et `rendu/` reconstruit (19,6 Mo).

---

# PARTIE III — La métrique est le CCC de Lin (consigne du 28/11, après-midi)

## Étape 14 — Passage au CCC (28/11)

**Rappel.** CCC(y, p) = 2Cov(y, p)/(Var y + Var p + (ȳ − p̄)²), par cible. Pour p = m + λu :
CCC = 2λκ/(τ² + λ²ν + (ȳ − m)²), maximal en m = ȳ, λ = τ/√ν où il vaut ρ = corr(y, u). La direction des
étapes 7-10 (professeurs, facteur, élève) reste bonne ; seule l'échelle finale change (plus de rétrécissement :
la prédiction finale doit avoir la moyenne ȳ et l'écart-type τ de la cible).

### 14.1 A2 — sub02 vérifié : **OK à déposer**
`sub02_T0_stretch2.5.csv` = T̄0 + 2,5·(T0 − T̄0) pour V et A (T̄0 = moyenne de T0 sur le test), écart max
5·10⁻⁸ (arrondi) ; en-tête, id, ordre, 372 812 lignes conformes. Bornage [0,1] : 3,0 % des valeurs (V), 2,4 % (A)
→ le calage utilise les statistiques exactes du fichier.

### 14.2 A3 — nouveau sub03 = T0 + 0,10
`scripts/make_submission.py --V T0 --A T0 --delta_V 0.10 --delta_A 0.10 --name sub03_T0_plus0.10`.
Valeurs > 1 avant bornage : **469 en V (0,13 %)**, 25 en A (0,007 %) ; bornées (format obligatoire).
sub03a (C_clean) et sub03b (T0 + 0,05) déplacés dans `work/submissions/EXCLU_NE_PAS_DEPOSER/`.

### 14.3 A1 — `src/metrics.py` : `ccc()`, `pearson()` ; `report()` donne CCC, corrélation, R²
Holdout (train groupé par texte) face à la pseudo-note C_clean (`scripts/13_candidate_analysis.py`) :

| candidat | corr V | corr A | CCC V | CCC A | R² V | R² A |
|---|---|---|---|---|---|---|
| T0 | 0,951 | 0,912 | 0,950 | 0,909 | 0,893 | 0,799 |
| T4 | 0,924 | 0,847 | 0,920 | 0,837 | 0,828 | 0,637 |
| C_eq_clean | 0,894 | 0,750 | 0,888 | 0,742 | 0,763 | 0,453 |
| tfidf_Cclean | 0,834 | 0,828 | 0,817 | 0,814 | 0,691 | 0,685 |
| cnn_Cclean | 0,766 | 0,763 | 0,702 | 0,704 | 0,574 | 0,568 |
| T56 | 0,537 | 0,230 | 0,526 | 0,221 | −0,09 | −0,80 |
| T1best | 0,353 | 0,054 | 0,290 | 0,037 | −1,10 | −3,36 |
| S_proc | 0,332 | 0,005 | 0,014 | 0,000 | — | — |
| S_fr | −0,328 | −0,034 | −0,063 | −0,005 | — | — |
(Fidélité à la pseudo-note, pas à la cible ; T0 est très corrélé à C_clean car C_clean-FR ≈ T0.)

### 14.4 A4 — `src/calibration.py` et `scripts/calibrate.py` réécrits (CCC)
- Système linéaire en (κ, S = τ² + ȳ², ȳ) : (2β_i/C_i)κ − S + 2p̄_iȳ = V_p,i + p̄_i², avec les **statistiques
  exactes** de chaque fichier (p̄, V_p, β = Cov(p, u)/ν) ; égal aux formules fermées de la consigne sans bornage
  (affichées aussi) ; moindres carrés si > 3 soumissions affines en T0. Contrôles τ² > 0, ȳ ∈ [0,1], |ρ_T0| ≤ 1.
  Monte-Carlo sur l'arrondi (± 0,5·10^−digits, `--digits 2` par défaut) → IC 95 % de ȳ, τ, κ, ρ_T0.
- **Test unitaire** (`scripts/test_calibrate.py` : 5 cibles synthétiques × 2 dimensions, CCC des vrais fichiers
  arrondis à 2 décimales) — **exigence ± 0,005 NON tenue partout** :
  - 3 soumissions : écart max ȳ 0,0145, τ 0,0140 ; 4 soumissions (sub04 = T0 calé ajouté, moindres carrés) :
    ȳ 0,0046, τ 0,0131.
  - Causes séparées : sans arrondi, l'écart est ≤ 0,0002 quand y est linéaire en T0 + bruit ; il monte à
    0,004-0,0075 (ȳ) quand y dépend non linéairement d'autres variables (le bornage de sub02 n'est plus
    « orthogonal ») et à 0,015 (τ) quand 3 % de la cible synthétique est tronquée à [0,1]. L'arrondi à
    2 décimales ajoute une largeur d'IC jusqu'à 0,08 sur ȳ dans le scénario le plus faible (ρ_T0 ≈ 0,4).
  - **Ce qui compte pour le score tient** : le CCC de T0 calé avec ces estimations reste à ≤ 0,014 de ρ_T0
    (tolérance du CCC à une erreur d'échelle). Une 4ᵉ soumission (sub04) réduit nettement l'incertitude sur ȳ.

### 14.5 A5 — `make_submission.py --calibrated`
p = ȳ + sign(κ_j)·(τ/√ν_j)·u_j (ȳ, τ de calibration.json ; signe de kappas.json, + par défaut). sub04 = T0
calé **ne peut être produit qu'après les scores de sub01-03** ; commande affichée par calibrate.py ; son CCC
prédit = ρ_T0 (à noter ici au moment du dépôt).

### 14.6 A6 — candidats à mesurer et complémentarité
- Nouveaux candidats (`scripts/12_more_candidates.py`) : **T56** (Warriner en anglais, FAN + Bonin en français,
  standardisés par langue sur le train, échelle de T0 ; défini partout) ; **S_fr** (indicatrice français) ;
  **S_proc** (−1 si formule de procédure, `src/structural.py`, motifs a priori ; part détectée train / test :
  Assemblée 26 % / 19 %, Sénat 34 % / 26 %, Communes 3,5 % / 5,2 %, Congrès 0 % — les textes du Congrès
  commencent par le nom de l'orateur, motifs à compléter).
- **T7 « intensité »** et la définition exacte du « candidat structurel » étaient dans la partie coupée de la
  consigne : non faits / définition provisoire ci-dessus.
- Corrélations sur le test (V) : r(tfidf, T0) 0,83 ; r(T56, T0) 0,46 ; r(S_proc, T0) 0,26 ; r(S_fr, T0) −0,12 ;
  (A) : r(tfidf, T0) 0,75 ; r(T56, T0) 0,13 ; r(S_proc, T0) 0,30 ; r(S_fr, T0) −0,16. C_clean et T4 sont à
  0,91-0,98 de T0 : redondants.
- **Proposition** (glouton sur le test, à partir de T0 dont le κ est gratuit, puis de l'élève) :
  V = tfidf_Cclean, S_fr, S_proc, T56 ; A = tfidf_Cclean, S_fr, T56, S_proc.
  Plan de dépôt : sub05 (V tfidf / A tfidf), sub06 (S_fr / S_fr), sub07 (S_proc / T56), sub08 (T56 / S_proc),
  sub09 mélange, sub10 réserve. `scripts/measure_candidates.py` calcule κ_j, ρ_j (statistiques exactes).

### 14.7 A7 — `scripts/blend.py` réécrit
w* = Σ⁻¹κ (Σ sur le test, Σ + εI si cond > 10⁶) ; p = ȳ + τ·(Σw_ju_j)/√(w*ᵀΣw*) ; CCC attendu √(κᵀΣ⁻¹κ)/τ ;
IC Monte-Carlo sur l'arrondi de tous les scores ; effet du bornage simulé (cible gaussienne compatible).
`--save-final DOSSIER` écrit les constantes pour predict.py.

**Répétition complète sur cible synthétique** (dossier isolé, aucun artefact réel touché) : y = 0,55 +
0,9·tfidf + 0,4·T56 + petits effets structurels + bruit, scores arrondis à 2 décimales. Calage : ȳ 0,5454 /
0,5479 (vrai 0,5500 / 0,5499), τ 0,1107 / 0,0845 (vrai 0,1081 / 0,0869). ρ mesurés ≈ vrais (tfidf 0,722 /
0,717 ; T56 0,614 / 0,613 ; A : tfidf 0,510 / 0,506). **Mélange : CCC réel V 0,761 / A 0,590** (meilleur seul
0,722 / 0,510 ; T0 calé 0,579 / 0,361) ; CCC annoncé 0,767 / 0,603 : légèrement optimiste (l'IC ne couvre que
l'arrondi). Bornage : < 0,1 % des valeurs, perte ≤ 0,003.

### 14.8 A8 (début seulement reçu) — calage final dans predict.py et le notebook
`src/final_predictor.py` : `<dossier élève>/final_calibration.json` (ȳ, τ, poids, moyennes ū_j **du test**,
σ de la combinaison) appliqué par `predict_file` ; composantes calculables : élève, T0 (colonnes), T4, S_fr,
S_proc, T56 (seulement si les lexiques sont présents : sur notre VM, jamais dans le rendu). Composante absente
→ **repli sur l'élève seul calé**, signalé. Vérifié : le test complet passé par predict.py redonne sub09 à 1e-7 ;
10 000 lignes en 10,1 s (CPU, dont T56) ; texte seul → repli signalé. Notebook : Section 7 remplacée par la
démonstration CCC ; 52 cellules, « Restart & Run All » sans erreur (22 s) ; rendu 19,6 Mo.
**Point ouvert** : si le contrôle du code tourne ailleurs que sur la VM, T56 n'est pas calculable (lexiques non
livrés) → le mélange final devrait se limiter à {élève, T0, S_fr, S_proc}, ou T56 être distillé dans l'élève.
