# Registre des candidats

Fichier généré par `src/candidates.py` — ne pas éditer à la main. Chaque candidat : `<nom>__{train,test}.parquet` (id, V, A, échelle native non bornée).

Familles : **1** colonnes fournies ; **2** lexique humain par morceaux ; **3** corpus annoté externe et combinaisons ; **4** élève TF-IDF entraîné de zéro ; **5** petit réseau entraîné de zéro.

Statut : **PROPRE** = autorisé (aucun modèle pré-entraîné) ; **EXCLU** = dépend de XLM-R ou de Qwen, historique seulement, jamais soumis.

| nom | statut | famille | description | ressources externes (licence) | temps | test V moy (σ) | test A moy (σ) | créé |
|---|---|---|---|---|---|---|---|---|
| `S_fr` | **PROPRE** | 1 | Indicatrice texte français (assemblee, senat) — candidat structurel | aucune | 0 s | 0.500 (0.500) | 0.500 (0.500) | 2026-11-28 12:57 |
| `S_proc` | **PROPRE** | 1 | −1 si formule de procédure (motifs a priori, src/structural.py), 0 sinon | aucune | 0 s | -0.189 (0.392) | -0.189 (0.392) | 2026-11-28 12:57 |
| `T0` | **PROPRE** | 1 | Moyenne NRC des organisateurs (nrc_V_mean, nrc_A_mean), sur la traduction anglaise | aucune (colonnes fournies) | 0 s | 0.564 (0.074) | 0.459 (0.057) | 2026-11-28 07:20 |
| `T4` | **PROPRE** | 1 | 1re composante principale des variables B/H orientées, échelle de T0 | aucune (colonnes fournies) | 2 s | 0.564 (0.073) | 0.461 (0.057) | 2026-11-28 07:20 |
| `T7` | **PROPRE** | 1 | Intensité sans lexique (texte brut) : ACP de 6 z-scores par chambre — « ! », « ? », majuscules, répétitions, intensificateurs (liste courte), interruptions ; orientée vers T0_A | aucune (liste courte de mots écrite par nous) | 30 s | -0.170 (1.151) | -0.170 (1.151) | 2026-11-28 12:55 |
| `T7eq` | **PROPRE** | 1 | Intensité sans lexique : somme des 6 z-scores par chambre (« ! », « ? », majuscules, répétitions, intensificateurs, interruptions) | aucune | 22 s | 0.045 (1.100) | 0.045 (1.100) | 2026-11-28 12:55 |
| `T1best` | **PROPRE** | 2 | NRC VAD v2.1 par phrases sur le texte original, négation, sans parenthèses (sent_neg1_par0, V et A) | NRC VAD v2.1 (+ traduction FR de la v1) — non commercial, non redistribuable | 33 s | 0.571 (0.079) | 0.455 (0.053) | 2026-11-28 09:13 |
| `T56` | **PROPRE** | 2 | Lexiques humains non NRC par phrases : Warriner (EN) / FAN + Bonin (FR), standardisés par langue (train), échelle de T0 ; sans mot reconnu → moyenne | Warriner 2013 ; FAN 2014 + Bonin 2018 (recherche, citation, non redistribués) | 46 s | 0.570 (0.078) | 0.463 (0.058) | 2026-11-28 12:57 |
| `C_clean` | **PROPRE** | 3 | Modèle à un facteur ancré sur T0, par langue : EN {T0, T5, T2_clean}, FR {T0, T6} (ψ_T0 commun), poids de Bartlett recalculés selon les professeurs présents | NRC VAD v2.1 (+ traduction FR de la v1) — non commercial, non redistribuable ; Warriner 2013 (recherche, citation) ; FAN 2014 + Bonin 2018 (recherche, citation) ; EmoBank (CC-BY-SA 4.0) | 656 s | 0.564 (0.072) | 0.459 (0.051) | 2026-11-28 09:13 |
| `C_eq_clean` | **PROPRE** | 3 | Moyenne simple des professeurs standardisés disponibles, par langue (EN {T0, T5, T2_clean}, FR {T0, T6}), échelle de T0 | NRC VAD v2.1 (+ traduction FR de la v1) — non commercial, non redistribuable ; Warriner 2013 (recherche, citation) ; FAN 2014 + Bonin 2018 (recherche, citation) ; EmoBank (CC-BY-SA 4.0) | 657 s | 0.567 (0.080) | 0.462 (0.054) | 2026-11-28 09:13 |
| `tfidf_Cclean` | **PROPRE** | 4 | TF-IDF mots 1-2 + caractères 2-5 (+ 14 variables A/F/G) + Ridge, entraîné de zéro sur C_clean (814,163 textes du train) ; R² holdout contre C_clean : V 0.691, A 0.685 | aucune à l'inférence (apprend une pseudo-note construite avec NRC, Warriner, FAN/Bonin, EmoBank) | 2189 s | 0.566 (0.065) | 0.459 (0.042) | 2026-11-28 09:53 |
| `cnn_Cclean` | **PROPRE** | 5 | CNN de caractères (4 blocs dilatés, 256 canaux, 1,491,842 paramètres, 2 époques ; + 14 variables A/F/G), entraîné de zéro sur C_clean (814,163 textes du train) ; R² holdout contre C_clean : V 0.574, A 0.568 | aucune à l'inférence (apprend une pseudo-note construite avec NRC, Warriner, FAN/Bonin, EmoBank) | 637 s | 0.567 (0.052) | 0.456 (0.037) | 2026-11-28 09:49 |
| `C1` | **EXCLU** | 3 | Analyse factorielle {NRC*, T2, T3d} : poids de Bartlett (V 0,20/0,46/0,33 ; A 0,05/0,22/0,73), échelle du signal LLM | NRC VAD v2.1 (+ traduction FR de la v1) — non commercial, non redistribuable ; EmoBank ; Qwen2.5 ; XLM-R | 60 s | 0.551 (0.147) | 0.351 (0.147) | 2026-11-28 07:20 |
| `C_eq` | **EXCLU** | 3 | Moyenne simple des 3 professeurs standardisés {NRC*, T2, T3d} (NRC* = T1best en V, T0 en A), échelle de C1 | NRC VAD v2.1 (+ traduction FR de la v1) — non commercial, non redistribuable ; EmoBank ; Qwen2.5 ; XLM-R | 0 s | 0.550 (0.149) | 0.351 (0.150) | 2026-11-28 07:20 |
| `T2` | **EXCLU** | 3 | XLM-R-base réglé sur EmoBank (V, A → (v−1)/4), fenêtres de 256 jetons pondérées | EmoBank (CC-BY-SA 4.0), XLM-R-base (MIT) | 685 s | 0.504 (0.068) | 0.522 (0.056) | 2026-11-28 07:20 |
| `T3d` | **EXCLU** | 3 | Qwen2.5-7B-Instruct 4 bits (20 000 textes, espérance des chiffres 1-9) distillé dans XLM-R-base, fenêtres de 256 jetons | Qwen2.5-7B-Instruct (Apache-2.0), XLM-R-base | 3241 s | 0.559 (0.172) | 0.343 (0.152) | 2026-11-28 07:20 |
| `tfidf_C1` | **EXCLU** | 4 | TF-IDF mots 1-2 + caractères 2-5 + Ridge (alpha 1) entraîné sur C1 (400,000 textes), texte seul ; R² holdout contre C1 : V 0.804, A 0.917 | aucune (apprend une pseudo-note qui, elle, en utilise) | 739 s | 0.551 (0.136) | 0.352 (0.141) | 2026-11-28 07:35 |

## Notes
- `C1` : poids probablement biaisés vers T2/T3d (erreurs corrélées entre deux XLM-R)
- `C_eq` : poids égaux : robuste au biais des poids de C1
- `T2` : EXCLU : dépend de XLM-R et/ou de Qwen (modèles pré-entraînés interdits, règle du 28/11)
- `T3d` : EXCLU : dépend de XLM-R et/ou de Qwen (modèles pré-entraînés interdits, règle du 28/11)
- `C1` : EXCLU : dépend de XLM-R et/ou de Qwen (modèles pré-entraînés interdits, règle du 28/11)
- `C_eq` : EXCLU : dépend de XLM-R et/ou de Qwen (modèles pré-entraînés interdits, règle du 28/11)
- `tfidf_C1` : EXCLU : dépend de XLM-R et/ou de Qwen (modèles pré-entraînés interdits, règle du 28/11)
