# Benchmarks — résumé des étapes 1 à 4 (28/11/2026)

Détails, commandes et raisons des choix : [JOURNAL.md](JOURNAL.md). Résultats bruts : `benchmarks/*.json`,
`teachers/stats_t0_t4.csv`, `logs/`.

## 1. Données (étape 1)
- Conversion CSV → parquet float32 : **23 s** au total ; train 487 Mo, test 213 Mo.
- Tous les faits de CLAUDE.md vérifiés : 869 896 / 372 812 lignes, id contigus et uniques,
  93 203 lignes par chambre au test (et 217 474 au train), aucune valeur manquante, aucun texte vide.
- 0,8 % des textes n'ont aucun mot NRC → toutes leurs variables NRC valent 0,5.
- `ctx_high_arousal_fraction` ≡ `nrc_A_fraction_above_060` (colonne dupliquée).

## 2. Professeurs T0 et T4 (étape 2)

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

- ACP de T4 : 1re composante = 48,9 % (V) et 62,1 % (A) de la variance ; tous les poids sont positifs
  après orientation. Ajustée sur le train, sauvegardée dans `artifacts/t4_pca_{V,A}.json`.
- **T4 ≈ T0 (r = 0,96-0,98)** : T4 n'apporte presque pas d'information indépendante.
- Soumissions prêtes (non envoyées), format vérifié par `scripts/check_submission.py` :
  `submissions/sub01_T0_raw.csv` (σ V 0,074, A 0,057) et `submissions/sub02_T0_stretch2.5.csv`
  (σ V 0,156, A 0,130 ; 3,0 % / 2,4 % des valeurs bornées à 0 ou 1).

## 3. Élève sur la pseudo-note T4 (étape 3)
Holdout commun : 5 % de train ∪ test = 62 135 textes. R² = 1−SSE/SST. La corrélation² est égale à ±0,001 près pour le TF-IDF ; pour XLM-R, elle est plus haute
de 0,001 à 0,014 (le plus grand écart est en V au Congrès américain).

### R² sur le holdout

| modèle | textes d'entraînement | V toutes | V AN | V Sénat | V UK | V US | A toutes | A AN | A Sénat | A UK | A US |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + Ridge | 50 000 | 0,698 | 0,634 | 0,710 | 0,648 | 0,809 | 0,676 | 0,650 | 0,643 | 0,639 | 0,778 |
| TF-IDF + Ridge | 200 000 | 0,764 | 0,712 | 0,772 | 0,731 | 0,850 | 0,745 | 0,724 | 0,718 | 0,725 | 0,826 |
| TF-IDF + Ridge | 600 000 | **0,796** | 0,751 | 0,800 | 0,776 | 0,869 | **0,778** | 0,757 | 0,754 | 0,767 | 0,847 |
| XLM-R-base, 1 époque | 200 000 | **0,783** | 0,743 | 0,766 | 0,784 | 0,871 | **0,745** | 0,736 | 0,710 | 0,695 | 0,836 |

### Vitesse et mémoire

| | TF-IDF + Ridge (CPU, 1 cœur) | XLM-R-base (RTX 5070, bf16) |
|---|---|---|
| entraînement 200 000 textes | 12,5 min (dont 8,5 min de choix d'alpha) | **4 min 41 s** (712 textes/s, 63 800 jetons/s) |
| entraînement 600 000 textes | 49 min (dont 35 min de choix d'alpha) | — |
| mémoire max | ~13 Go de RAM (600 000) | **9,05 Go de GPU** (11,6 Gio utilisables) |
| inférence | 0,2 s pour 62 k (hors vectorisation) | 2 635 textes/s sur GPU ; ~34 textes/s sur CPU |

### Temps estimé pour le corpus complet (XLM-R, temps ∝ jetons)
- Tokenisation de 1,24 M textes : 88 s. Longueur XLM-R : médiane 53, p99 484, **max 629 jetons** ;
  **12,6 % des textes > 256 jetons** (US 22 %).
- 1 époque sur le train complet (870 k textes, 77,8 M jetons) : **≈ 20 min**.
- 1 époque sur train ∪ test (1,24 M textes, 111,9 M jetons) : **≈ 29 min** ; 2 époques ≈ 1 h.
- Inférence du test complet : ≈ 2 min 20 s. Contrôle live (10 000 lignes) : **≈ 4 s sur GPU, ≈ 5 min sur CPU**.

## 4. Ce que cela veut dire
- **T4 est lexical** : un sac de mots l'imite presque aussi bien que XLM-R (écart +0,02 en V, nul en A à
  données égales ; TF-IDF 600 k > XLM-R 200 k). Ce benchmark mesure la fidélité au professeur, pas le score
  attendu au leaderboard : un élève parfait sur T4 vaudrait T4.
- XLM-R n'est **pas limité par le calcul** : le corpus complet tient en ~30 min par époque.
- Prédictions rétrécies (σ préd/σ prof = 0,83-0,96) : à recaler si la métrique est 1−SSE/SST.

## 5. Recommandations après l’étape 3 (en partie réalisées la nuit du 28/11 — voir § 7)
1. **Envoyer les soumissions 1 et 2 en premier** (2 essais sur 10). L'écart de score entre les deux dit si
   le R² est une corrélation² (scores quasi égaux) ou 1−SSE/SST, et dans quel sens va l'échelle. Ne pas
   gaspiller d'essai sur T4 seul (r = 0,98 avec T0).
2. **Priorité aux professeurs contextuels, T2 (EmoBank) et T3 (LLM)**, avant tout entraînement long de
   l'élève. Avec seulement T0, T1 et T4, tous dérivés de NRC, les erreurs des professeurs sont corrélées :
   l'analyse factorielle à un facteur surestimerait ρ². Ne garder qu'un seul représentant de la famille
   NRC-variables (T0 ou T4) dans le modèle factoriel.
3. **Refaire le benchmark 3a/3b sur la pseudo-note combinée**, avec le même holdout et le même échantillon :
   c'est là que l'écart XLM-R − TF-IDF doit se creuser. Si ce n'est pas le cas, l'ensemble TF-IDF + XLM-R
   est une option bon marché.
4. **Élève final** : 1 époque sur train ∪ test (≈ 30 min) avec un budget de 12 288 jetons et
   `expandable_segments`. 2 époques ≈ 1 h, à valider avec toi (seuil d'une heure).
5. **Longueur des textes** : plutôt que tronquer à 256 (12,6 % des textes), découper en morceaux de
   ≤ 256 jetons et faire une moyenne pondérée par la taille des morceaux, comme la cible
   (`chunks_weighted_mean`). Même coût en jetons, et le prétraitement de predict.py reste simple.
6. **Variables tabulaires de la tête** : ne pas y mettre les variables `nrc_*` / `ctx_*` tant que la
   pseudo-note en dérive, sinon l'élève recopie le professeur. Choisir les ~14 variables parmi les familles
   A, F, G (longueur, ponctuation, pronoms…).
7. Pistes de calage peu coûteuses : la note des 0,8 % de textes sans mot NRC (0,5 fixe), et la dépendance du
   σ à la longueur du texte (σ de T0 plus grand au test en France, où les textes ont moins de mots NRC).

---

## 6. Nuit du 28/11 — professeurs T1, T2, T3, pseudo-note C1, élève sur C1 (étape 4)

### Professeurs
| professeur | ce que c'est | qualité / coût |
|---|---|---|
| T1 | NRC VAD **v2.1** par morceaux sur le texte original (FR : traduction v1 → notes v2.1), 8 variantes | 33 s ; meilleure : V = `sent_neg1_par0` (phrases, négation, sans parenthèses), A = T0 (aucune variante T1 ne fait mieux) |
| T2 | XLM-R-base réglé sur EmoBank, appliqué par fenêtres de 256 jetons | test EmoBank : **V R² 0,549 (r 0,76), A R² 0,262 (r 0,55)** ; 11 min 25 s |
| T3 | Qwen2.5-7B-Instruct 4 bits, 20 000 textes (22 504 fenêtres), chiffres 1-9 lus dans les logits | 31 min 45 s ; pic 9,5 Go ; σ ≈ 0,19 (3× NRC) |
| T3d | XLM-R distillé sur T3, appliqué partout | R² hors pli contre T3 : **V 0,656, A 0,778** ; 22 min |

Découverte : les variables `nrc_*` des organisateurs viennent de la **v2.1** du lexique (r = 0,94 et même
couverture sur les textes anglais), pas de la v1.

### Analyse factorielle globale (20 000 textes)
| | ρ² NRC* | ρ² T2 | ρ² T3 | ρ² combinaison | poids C1 (NRC* / T2 / T3d) |
|---|---|---|---|---|---|
| Valence | 0,39 | **0,65** | 0,41 | **0,76** | 0,20 / 0,46 / 0,33 |
| Arousal | 0,09 | 0,43 | **0,64** | **0,72** | 0,05 / 0,22 / 0,73 |

Par chambre, l'estimation à 3 professeurs donne des cas de Heywood (un professeur à ~97 % du poids) : non
utilisée. C1 (test) : V 0,551 (σ 0,147), A 0,351 (σ 0,147) ; **r(C1, T0) = 0,54 (V) et 0,33 (A)**.

### Élève sur C1 (holdout 62 135 textes, 200 000 textes, 1 époque)
| | V | A | temps |
|---|---|---|---|
| TF-IDF + Ridge | 0,784 | 0,909 | ~12 min CPU |
| XLM-R fenêtres 256 | **0,945** | **0,975** | 5 min 21 s GPU (703 fenêtres/s, 9,05 Go) |

Extrapolation XLM-R en fenêtres : 1 époque train ∪ test ≈ **33 min**, 2 époques ≈ **1 h 07** ; inférence
du test ≈ 2 min 45 s ; contrôle live 10 000 lignes ≈ 5 s (GPU).

## 7. Recommandations mises à jour
1. **Soumissions prioritaires** (format vérifié, rien n'est envoyé) : `sub01_T0_raw`,
   `sub02_T0_stretch2.5` et `sub03_C1_teacher`. Comme C1 et T0 ne sont corrélés qu'à 0,54 (V) et 0,33 (A), le
   leaderboard tranchera clairement si la cible ressemble au lexique ou aux professeurs contextuels.
   1 contre 2 donne la formule du R² et l'échelle ; 1 contre 3 donne la famille de professeurs.
2. Si C1 gagne : lancer l'élève final sur C1 (2 époques ≈ 1 h 07, à valider) avec ~14 variables A/F/G
   dans la tête. Si T0 gagne : redonner du poids à NRC (C1 n'est pas la bonne combinaison) et vérifier
   d'abord l'arousal, où C1 ≈ T3d.
3. **Réserves sur C1** : T2 et T3d sont deux XLM-R lisant le même texte, donc leurs erreurs sont
   probablement corrélées et leurs λ optimistes ; et l'échelle de C1 (celle du LLM) est provisoire, à recaler
   avec p = m + λ·u.
4. Améliorations peu coûteuses : T2-A choisi à l'époque 1 (dev 0,32 contre 0,28) ; un 4e professeur
   indépendant (autre LLM, ou T3 en français) rendrait le modèle factoriel testable et stabiliserait les
   estimations par chambre ; une lemmatisation française améliorerait la couverture de T1-FR (0,43).
5. Licences : NRC VAD (non commercial, **pas de redistribution** : ne pas publier `work/external/`),
   EmoBank CC-BY-SA 4.0, Qwen2.5 Apache-2.0, XLM-R MIT. À citer dans le rendu.

---

## 8. Matin du 28/11 — candidats, calage, robustesse, notebook (étape 5)
- **Registre** `work/candidates/REGISTRY.md` : T0, T4 (fam. 1) ; T1best (2) ; T2, T3d, C1, C_eq (3) ;
  tfidf_C1 (4, R² holdout contre C1 : V 0,804 / A 0,917). C_eq ≈ C1 en valence (r = 0,99) mais pas en
  arousal (0,91 ; C_eq reprend du T0).
- **Soumissions prêtes** (format vérifié) : sub01, sub02 (déposées) ; `sub03a_corr2__C1` si le score est une
  corrélation², `sub03b_R2__T0_plus0.05` s'il s'agit du R² classique. `make_submission.py` permet de mélanger
  deux candidats et de régler m, λ par cible.
- **Calage** (`calibrate.py`) : forme fermée + raffinement avec les statistiques exactes ; sur cible
  synthétique, ȳ retrouvé à ≤ 0,005 et τ à ≤ 3 % avec des scores arrondis à 4 décimales.
- **Robustesse** : élève avec 14 variables A/F/G et masquage de 20 % ; élève d'essai (60 000 textes,
  1 époque) : R² contre C1 V 0,922 / A 0,953, **texte seul 0,921 / 0,950**. `predict.py` : 10 000 lignes en
  ~10 s (GPU) / 431 s (CPU) ; id, source et variables manquants réparés et signalés.
- **Notebook** `notebooks/hickathon7_pipeline.ipynb` : autonome (code de src/ recopié), RETRAIN = False,
  exécuté sans erreur en 45 s ; reproduit C1 à 6·10⁻⁸ près.

## 9. Rendu PROPRE (règles du 28/11 : aucun modèle pré-entraîné ; tout appris sur le train)

Les sections 1-8 utilisent XLM-R/Qwen ou un holdout tiré dans train ∪ test : **historique**. Nouveau holdout :
5 % des textes **distincts** du train, groupés (55 733 lignes, 35 066 textes) — le test ne partage aucun texte
avec le train. R² = 1 − SSE/SST contre la pseudo-note **C_clean**.

| élève | données | R² V | R² A | distincts V / A | texte seul V / A | 10 000 lignes | modèle | entraînement |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + Ridge (+14 variables) | 50 000 | 0,561 | 0,597 | 0,529 / 0,394 | 0,551 / 0,593 | 6,4 s CPU | 5,4 Mo | 102 s |
| **TF-IDF + Ridge (+14 variables)** | **814 163** | **0,691** | **0,685** | 0,649 / 0,519 | 0,686 / 0,683 | **7,7 s CPU** | 10,6 Mo | 36,5 min, 24,7 Go |
| CNN de caractères (+14 variables) | 100 000 | 0,214 | 0,001 | — | — | — | 5,7 Mo | 2 min |
| CNN de caractères (+14 variables) | 814 163 | 0,574 | 0,568 | 0,533 / 0,359 | 0,545 / 0,561 | 1,3 s GPU / 35 s CPU | 5,7 Mo | 10,6 min, 7,4 Go |
| 0,8·TF-IDF + 0,2·CNN | — | 0,700 | 0,696 | — | — | — | — | — |

Par chambre (TF-IDF complet, lignes) : V assemblee 0,561, senat 0,625, uk 0,795, us 0,854 ; A 0,677, 0,688,
0,601, 0,804. **Recommandation** : élève du contrôle = TF-IDF (meilleur seul, CPU) ; le CNN est un candidat
de mélange (gain ≈ +0,01).

Professeurs PROPRES et combinaison : voir JOURNAL.md, étapes 7-8 (T2_clean : R² test EmoBank V 0,312 / A 0,162 ;
C_clean ρ² combiné V 0,81 (en) / 0,80 (fr), A 0,90 / 0,79, avec une instabilité en arousal anglais).
