# KairosFM : Vers un modèle fondationnel au niveau des octets pour chaque modalité

**Envelopper les backbones parallèles dans un codec pyramidal : vérifications de bonne santé à très petite échelle**

Fabien Furfaro — Code et configurations : <https://github.com/fabienfrfr/Kairos>
Décembre 2026

*Traduction française du fichier [`kairos_paper.tex`](./kairos_paper.tex). Les citations sont données auteur–année ; la bibliographie complète figure dans [`kairos_references.bib`](./kairos_references.bib).*

---

## Résumé

**Contexte.** Les modèles de langage s'appuient généralement sur un tokenizer subword, qui les relie au texte seul. Kairos lit des octets bruts provenant de six modalités et laisse un PyramidalCodec appris les grouper : il encode la séquence en vues parallèles à plusieurs tailles de patchs, exécute un backbone de type Transformer dessus, puis décode vers les octets. Le backbone combine un DeltaNet à gating bidirectionnel et une attention fenêtrée avec des experts mixtes (MoE) creux, et est entraîné par débruitage. Ce travail examine si l'architecture assemblée peut être optimisée, préalable à l'évaluation de son utilité.

**Méthodes.** Des tests de surapprentissage sur une phrase répétée (2–8 M de paramètres) et sur quelques lignes réelles par modalité (4,1 M) vérifient l'optimisation et ne visent pas à mesurer la généralisation ; un bref pilote suit la perte sur des lignes non vues. Tous les tests ont été relancés après trois corrections : mixers résiduels dans le codec, positions absolues et tête de sortie non liée.

**Résultats.** Les corrections accélèrent la mémorisation (59 pas contre 212 pour atteindre une perte de 1 sur la base), au point que la plupart des tests saturent. La perte sur données non vues ne s'améliore pas : dans le pilote, elle passe de 4,30 à 4,98 tandis que la perte d'entraînement descend de 4,14 à 3,88.

**Conclusions.** L'implémentation corrigée s'optimise efficacement. La généralisation n'est pas démontrée et relève du pré-entraînement, qui n'est pas encore terminé. Le dimensionnement 200 M/25 M est analytique.

---

![Flux de données et d'entraînement de Kairos](./kairos_architecture.png)

**Figure (ouverture) — Flux de données et d'entraînement de Kairos. Chaque modalité devient un unique flux d'octets (§3.1) ; un seul mécanisme de masquage sert les trois étapes du curriculum.** *(Source : [`kairos_architecture.pdf`](./kairos_architecture.pdf))*

## 1. Introduction

Les petits modèles de langage (Liu et al., 2024 ; Allal et al., 2025 ; Gemma Team, 2025) sont souvent entraînés bien au-delà du ratio Chinchilla (Hoffmann et al., 2022) pour réduire le coût d'inférence. Lorsque l'entraînement se déroule sur une seule machine locale, le coût d'entraînement compte aussi. Kairos combine trois leviers d'efficience : un mélange de séquence sous-quadratique, par attention fenêtrée (Beltagy et al., 2020 ; Jiang et al., 2023), modèles à espace d'états (Gu & Dao, 2023) et règle du delta (Yang et al., 2024a, 2024b) ; des MoE creux (Shazeer et al., 2017 ; Fedus et al., 2022 ; Dai et al., 2024 ; DeepSeek-AI, 2024) ; et une diffusion discrète (Austin et al., 2021 ; Lou, Meng & Ermon, 2023 ; Sahoo et al., 2024 ; Nie et al., 2025), qui généralise la modélisation masquée (Devlin et al., 2019). Il abandonne également le tokenizer subword (Xue et al., 2022 ; Yu et al., 2023 ; Pagnoni et al., 2024), étendant à six modalités une idée explorée d'abord sur deux (Furfaro, 2024).

Ce travail pose deux questions : cette combinaison peut-elle amener la perte de débruitage d'une séquence d'octets fixe près de zéro, et quels choix de conception déterminent sa vitesse ? Les expériences sont des tests de surapprentissage volontaire. Ajuster une phrase ou quelques lignes vérifie que les gradients atteignent tous les composants et que la capacité du modèle est suffisante ; aucune généralisation n'est attendue d'un tel protocole, et un ajustement plus rapide peut s'accompagner d'une perte plus élevée sur des passages non vus. La généralisation est évaluée séparément, par les entraînements pilote et complet. Le modèle corrigé mémorise rapidement ces ensembles (§5.1), de sorte que la plupart des tests saturent ; la généralisation reste à démontrer.

**Contributions :**

1. Un PyramidalCodec qui enveloppe des backbones parallèles et constitue l'interface unique entre les octets bruts et eux (§3.2).
2. L'architecture, spécifiée à partir de son implémentation (figure d'ouverture, §3).
3. Des tests de convergence semés sur le codec, l'attention et les choix d'entraînement, un balayage de la taille de patch et des tests d'un exemple par modalité et par facteur d'échelle (§5).
4. Un effet observé sur une seule exécution et non reproduit sous contrôles (§5.4).
5. Une ablation de trois corrections d'implémentation et de leur effet sur la mémorisation et sur le texte non vu (§5.1).

## 2. Travaux connexes

**Attention efficace.** L'attention pleine (Vaswani et al., 2017) est quadratique. Kairos exécute une règle du delta à gating (Yang et al., 2024a, 2024b) et une fenêtre glissante (Beltagy et al., 2020 ; Jiang et al., 2023) avec embeddings rotatifs (Su et al., 2024), toutes deux bidirectionnelles, couplées par des projections partagées comme dans TPTT (Furfaro, 2025). L'attention à groupes de requêtes (Ainslie et al., 2023) est prise en charge mais non exercée. Mixture-of-Depths (Raposo et al., 2024) apprend quelles positions reçoivent du calcul à chaque couche ; le routeur d'échelles de Kairos choisit les échelles d'après la modalité.

**Modèles au niveau des octets et hiérarchiques.** ByT5 (Xue et al., 2022) supprime le tokenizer subword. MegaByte (Yu et al., 2023) et le Byte Latent Transformer (Pagnoni et al., 2024) regroupent des octets en patchs ; les Hourglass Transformers (Nawrot et al., 2022) raccourcissent puis réétendent la séquence, et Perceiver-IO (Jaegle et al., 2021) lit des entrées brutes vers un tableau latent. Kairos traite au contraire plusieurs échelles de patchs d'une même séquence en parallèle. H-Net (Hwang, Wang & Gu, 2025) apprend de bout en bout des frontières de découpage dépendant du contenu, et Bolmo (Minixhofer et al., 2025) convertit des modèles subword en modèles au niveau des octets à frontières apprises, à une échelle (1 et 7 milliards) bien au-delà de la nôtre ; Kairos utilise des tailles de patch fixes. Contrairement au Next-Concept Modeling (Kumbong et al., 2026), il ne les quantifie pas.

**Diffusion, flow matching et entraînement.** La corruption suit la transition uniforme du D3PM (Austin et al., 2021), le poids de perte suit MDLM (Sahoo et al., 2024), avec autoconditionnement (Chen, Zhang & Hinton, 2022). C'est aussi une marche du flow matching discret (Gat et al., 2024) ; les modèles de langage à flow matching continu (Hu et al., 2026 ; Chen et al., 2026 ; Lee et al., 2026) ne sont pas utilisés ici. Nous testons Muon (Jordan et al., 2024 ; Liu et al., 2025) et des tirages structurés de niveau de bruit, liés au diffusion par blocs (Arriola et al., 2025).

**Mémoire et résidus.** La mémoire récurrente a été transportée à travers des segments (Dai et al., 2019), apprise au moment du test (Behrouz, Zhong & Mirrokni, 2025) et greffée dans des transformers (Furfaro, 2025) ; Kairos ne fait que gater l'état initial du DeltaNet. Les sommes résiduelles fixes (He et al., 2016) sont remplacées par Block-AttnRes (Kimi Team, 2026).

**Directions connexes non utilisées ici.** Qwen3.8-Flash-Next (Qwen Team, 2026) combine trois d'entre elles. La *mémoire n-gramme* effectue une recherche d'embeddings dans le contexte local (Roy et al., 2022 ; Cheng et al., 2026), un homologue fondé sur des tables du regroupement que notre codec apprend. Son *residu à gating* élargit le flux résiduel en quatre branches, s'appuyant sur les Hyper-Connections (Zhu et al., 2024 ; Xie et al., 2025) et le gating élément par élément (Qiu et al., 2025) ; ses auteurs rapportent une perte au niveau du Full AttnRes et légèrement inférieure au Block-AttnRes. La *prédiction multi-jetons* (Stern, Shazeer & Uszkoreit, 2018 ; Gloeckle et al., 2024) entraîne plusieurs jetons futurs à la fois. Kairos n'implémente aucune des trois.

**Positionnement.** Notre contribution principale est le PyramidalCodec. Des modèles de langage multi-échelles existent : Subramanian et al. (2020) apprennent des représentations textuelles à plusieurs échelles, le Hierarchical Reasoning Model (Wang et al., 2025) couple des modules récurrents à deux échelles de temps, et MegaByte regroupe des octets en patchs. Le codec s'en distingue par sa conception : il lit un flux d'octets multimodal comme des vues parallèles, enveloppe un backbone autour de chaque échelle, achemine chaque modalité vers un sous-ensemble d'échelles et les fusionne à nouveau en octets. Nous n'avons connaissance d'aucun antérieur combinant cette architecture, même s'il n'y a pas eu de recherche systématique dans la littérature. Les autres composants sont assemblés à partir des travaux ci-dessus, avec un gate mémoire inter-sessions comme addition secondaire.

## 3. Modèle

Le pseudo-code du codec, de l'agrégation résiduelle, du gate mémoire et du pas d'entraînement figure à l'appendice A.

### 3.1 Tokenizer multimodal au niveau des octets

Le tokenizer hérite de ByT5 (Xue et al., 2022) : un vocabulaire unique de 290 entrées (3 identifiants spéciaux, 256 valeurs d'octet, 31 marqueurs) sert toutes les modalités (tableau 1). Les segments sont enveloppés dans des délimiteurs de modalité et de canal. Chaque position porte aussi un identifiant de modalité, qui pilote le routeur du codec, et un identifiant de famille d'octets nommant son plan d'octets (18 identifiants). Un flottant $x\in[\ell,u]$ devient $n=2$ octets big-endian (équation 1) ; les plages fixes évitent le besoin d'en-têtes, et le sous-échantillonnage éventuel avant quantification est avec perte.

Équation (1) — quantification :

$$q=\Big\lfloor \text{clip}\Big(\frac{x-\ell}{u-\ell},\,0,\,1\Big)\,(256^{n}-1)\Big\rfloor,\qquad b_k=\Big\lfloor q/256^{\,n-1-k}\Big\rfloor \bmod 256,$$

**Tableau 1 — Sérialisation des octets par modalité ; le format contrôle suit Furfaro (2024).**

| Modalité | Sérialisation des octets | Marqueurs | Familles |
|---|---|---|---|
| Texte | octets UTF-8 | aucun | 1 |
| Image | octets R, G, B entrelacés, ligne par ligne | `<ENDLINE>` par ligne | 3 |
| Vidéo | trames d'image en séquence | `<ENDLINE>`, `<ENDFRAME>` | 3 (partagées) |
| Audio | plans à 2 octets d'échantillons sous-échantillonnés | `<TICK>` toutes les 16 000 unités | 2 |
| Lidar | (x, y, z, intensité), 2 octets chacun | `<PTSEP>` tous les 32 points | 8 |
| Contrôle | action et état, 2 octets chacun, entrelacés | `<OBS>` pour l'état seul | 4 |

### 3.2 PyramidalCodec : une architecture autour de backbones parallèles

L'idée est de lire une même phrase à plusieurs niveaux de zoom : sur la figure ci-dessous (`kairos_codec.pdf`), 27 octets sont vus comme 9 groupes de 3 et comme 3 groupes de 9, puis les vues sont fusionnées pour prédire chaque octet. La sérialisation des octets ci-dessus n'a pas de vocabulaire appris. Regrouper des octets en unités plus larges — le rôle du tokenizer subword — est appris à l'intérieur du réseau : le codec se branche après l'embedding des octets, enveloppe un backbone de type Transformer par échelle, et décode à nouveau vers les octets en sortie. Un embedding d'octet et ce codec remplacent donc les tokenizers, embeddings et encodeurs/décodeurs par modalité d'un pipeline multimodal classique. Aucun baseline sans tokenizer ni sans codec n'est encore comparé ; son bénéfice reste à démontrer.

Les embeddings de jeton et de famille sont fusionnés linéairement ; puis ramenés à une moyenne quadratique unitaire et additionnés à un embedding de position absolue appris ; une tête de sortie aux poids propres (non liée à l'embedding d'entrée) prédit les deux. Le codec (figure ci-dessous) construit $S$ vues avec des tailles de patchs $p_s=\text{stride}^s$. Un mixer bas-rang partagé ($r=\max(8,d/4)$) résiduel comme tous les mixers du codec ($x+\mathrm{mixer}(x)$), est suivi, par échelle, d'une convolution groupée à pas (depthwise par défaut), ou en mode `patch` d'un seul `Linear` lié. Chaque échelle passe par son propre backbone ou par un backbone partagé, et un routeur envoie chaque modalité vers un sous-ensemble d'échelles. Les échelles décodées sont concaténées puis fusionnées.

![Chaque échelle du codec lit la même entrée corrompue en parallèle](./kairos_codec.png)

**Figure — Chaque échelle du codec lit en parallèle la même entrée corrompue (ici stride 3, texte acheminé vers les échelles 1–2). Les octets rouges sont corrompus ; le modèle n'est pas informé desquels. La ligne de sortie est la cible, non une prédiction.** *(Source : [`kairos_codec.pdf`](./kairos_codec.pdf))*

### 3.3 LiZAttention2

Chaque couche exécute sur la même entrée une branche d'attention fenêtrée bidirectionnelle et une branche DeltaNet à gating bidirectionnelle, avec des projections Q/K/V/O partagées (`liz2_share_qkv=False` les sépare). Les sorties sont concaténées, normalisées (Zhang & Sennrich, 2019) et projetées de nouveau vers $d$ (algorithme 1).

**Algorithme 1 — Avant-propagation LiZAttention2 (une couche).** Entrée : $x\in\mathbb{R}^{B\times L\times d}$ ; projections partagées $W_q, W_k, W_v, W_o$.
1. $o^{\mathrm{swa}} \leftarrow W_o\,\mathrm{BidirWindowAttn}(\mathrm{RoPE}(W_q x),\ \mathrm{RoPE}(W_k x),\ W_v x;\ w)$
2. Pour $\mathrm{dir}\in\{\mathrm{fwd},\ \mathrm{bwd}\}$ :
   - $x' \leftarrow x$ si fwd, sinon $\mathrm{flip}(x)$ *(inversion le long de l'axe séquence)*
   - $(q, k, v) \leftarrow \mathrm{SiLU}\cdot\mathrm{DepthwiseCausalConv}([W_q x';\ W_k x';\ E_v W_v x'])$ *($E_v$ : expansion des valeurs)*
   - $\beta \leftarrow \sigma(W_\beta x')$ ; $g \leftarrow -\exp(A_{\log})\cdot\mathrm{softplus}(W_a x' + b_{dt})$ *(par tête)*
   - $o^{\mathrm{dir}} \leftarrow \mathrm{GatedDeltaRule}(q, k, v;\ g, \beta)\odot\mathrm{SiLU}(W_g x')$ *($q$, $k$ normalisés L2)*
3. $o^{\Delta} \leftarrow W_o\, W_{\mathrm{lr}}\,\mathrm{RMSNorm}([o^{\mathrm{fwd}};\ \mathrm{flip}(o^{\mathrm{bwd}})])$
4. Retourner $W_{\mathrm{mix}}\,\mathrm{RMSNorm}([o^{\mathrm{swa}};\ o^{\Delta}])$ *($2d \to d$)*

### 3.4 Block-AttnRes, MoE creux et gate mémoire

L'entrée de chaque couche est un mélange softmax appris entre l'embedding et les sommes antérieures par blocs (Kimi Team, 2026), uniforme à l'initialisation (taille de bloc 1 correspond au DenseNet : Huang et al., 2017). `KairosMoE` hérite de la couche d'experts routés de DeepSeek-V3 (DeepSeek-AI, 2024) — il en modifie seulement l'initialisation des experts ; sans MoE, `KairosFFN` est le MLP de Qwen2 (Qwen Team et al., 2024). Les paramètres actifs valent :

Équation (2) — paramètres actifs :

$$N_{\text{act}}=N_{\text{total}}-N_{\text{expert}}+N_{\text{expert}}\frac{k}{E},$$

Le gate mémoire est une attention croisée à tête unique et bas-rang qui amorce chaque état DeltaNet depuis une banque laissée par des séquences antérieures (propagation avant uniquement).

### 3.5 Objectif de débruitage et curriculum

Chaque ligne tire $p\sim U(\varepsilon,p_{\max})$ ; les positions sélectionnées avec probabilité $p$ sont remplacées par des jetons aléatoires, sans indicateur. Le modèle prédit là les octets propres, avec une entropie croisée pondérée par $\min(c,\,1+\alpha(1/p-1))$. L'autoconditionnement est appliqué à la moitié des lots. Le curriculum va de $(p_{\max},\alpha)=(0{,}3;\,0)$ (MAE) par transition linéaire vers $(1;\,1)$ (diffusion). Une corruption `<MASK>` explicite est également disponible.

## 4. Protocole expérimental

Trois échelles sont tenues à part (tableau 2). Les ablations lancent `kairos overfit` sur `configs/ablations/` (`torch==2.16.0`, CPU) : 16 copies d'une phrase de 440 octets coupée à 128 jetons, lot de 4, 600 pas, $p_{\max}=0{,}3$, sans repondération, fenêtre $w=128$ (globale à l'échelle la plus fine). *Perte min.* est la plus basse perte d'entraînement par pas. Données d'entraînement et d'évaluation coïncident : cela mesure la vitesse de mémorisation. Les graines sont 0, 1, 2 ou plus ; ± est l'écart-type de l'échantillon.

**Tableau 2 — Les trois échelles.** Les résultats d'ablation ne se transfèrent pas automatiquement à la configuration du notebook (`configs/pretrain_real.yaml`) ; la cible n'a jamais été instanciée.

| | Ligne base ablation | Configuration notebook | Cible (dimensionnement seul) |
|---|---|---|---|
| d_model ; têtes (dim. de tête) | 64 ; 4 (16) | 64 ; 4 (16) | — |
| Couches du backbone | 1 | 4 | — |
| Stride du codec ; échelles S | 5 ; 4 | 3 ; 4 | — |
| Mode du codec | `conv`, 1 canal par groupe | `conv`, 8 canaux par groupe | — |
| Taille de bloc AttnRes | 1 | 4 | — |
| Feed-forward | dense, I=2048 | 7 routés (k=1) + 1 partagé, I=544 | 32 routés (k=4) |
| Backbone partagé entre échelles | non | oui | — |
| Gate mémoire | off | on | — |
| N_total | 2,26 M | 4,07 M (mesuré) | 200 M |
| N_act | N_total | 1,56 M (N_total − 2,51 M, équation 2) | 25 M |
| Données d'entraînement | 16 phrases identiques, 600 pas | vérifications de bonne santé | 30 Md de jetons (budget) |

## 5. Résultats

Nous quantifions d'abord l'effet des trois corrections, comparons ensuite les choix de conception, examinons la reproductibilité d'un effet observé, puis rapportons les expériences de mémorisation et le pilote sur données multimodales réelles. Sauf mention contraire, les résultats proviennent du modèle corrigé.

### 5.1 Effet des corrections d'implémentation

La version précédente utilisait des mixers de codec sans chemin résiduel, aucun encodage de position absolue et une tête de sortie liée. Le tableau 3 présente une ablation où chaque correction est retirée tour à tour. Ensemble, elles réduisent de 212 à 59 le nombre de pas nécessaires à la mémorisation ; retirer les mixers résiduels ou les positions fait perdre une partie de ce gain. Délier la tête implique un compromis : la mémorisation est plus rapide qu'avec une tête liée (59 pas contre 101), mais la perte sur les passages non vus est plus élevée pour les quatre graines (3,68 contre 3,44). Les résultats rapportés utilisent la tête non liée ; les configurations d'entraînement du dépôt sont depuis revenues à la tête liée.

**Tableau 3 — Mémoriser plus vite ne veut pas dire mieux prédire un texte non vu (moyenne ± écart-type, quatre graines ; 600 pas sur 16 exemples, et 1 000 pas sur 48 passages avec 24 tenus à part).** Entrée(s) `ablation`, `ablation_unseen`.

| Modèle | Pas jusqu'à une perte ≤ 1 | CE non vue |
|---|---|---|
| Avant les corrections | 212 ± 17 | 3,50 ± 0,03 |
| Les trois corrections | 59 ± 3 | 3,68 ± 0,10 |
| Sans mixers résiduels | 92 ± 8 | 3,56 ± 0,02 |
| Sans positions absolues | 141 ± 20 | 3,55 ± 0,02 |
| Avec tête liée | 101 ± 3 | 3,44 ± 0,03 |


### 5.2 Codec et attention

Les variantes du codec diffèrent en vitesse de mémorisation, bien moins qu'avant les corrections. Les codecs patch et convolutifs multi-canaux atteignent une perte de 1 en 40 à 45 pas et le codec depthwise en 59 (tableau 4), contre 86 à 178 et 232 dans la version précédente (l'ablation du tableau 3, une relance séparée de l'ancienne base sur quatre graines, donne 212). Les codecs les plus rapides ont aussi plus de paramètres. `liz2` et SWA seul ne sont pas clairement séparés (59 pas contre 62).

**Tableau 4 — La vitesse sépare les codecs, la perte finale très peu (graines 0–4, ou 0–2 pour les deux plus gros ; 600 pas ). Entrée `tables`.**

| Configuration | Graines | Perte min. (moyenne ± écart-type) | Moyenne des 100 derniers pas | Pas jusqu'à ≤ 1 | Paramètres |
|---|---|---|---|---|---|
| `liz2`, codec depthwise (base) | 5 | 0,0069 ± 0,0002 | 0,0080 | 59 | 2,26 M |
| `vanilla` (SWA seul), codec depthwise | 5 | 0,0072 ± 0,0003 | 0,0085 | 62 | 2,09 M |
| Codec `conv`, 8 canaux par groupe | 5 | 0,0069 ± 0,0002 | 0,0077 | 45 | 2,78 M |
| Codec `conv`, dense (64 canaux par groupe) | 3 | 0,0059 ± 0,0002 | 0,0066 | 40 | 8,38 M |
| Codec `patch` (un `Linear` par échelle) | 3 | 0,0050 ± 0,0003 | 0,0056 | 45 | 5,21 M |

Les balayages à une exécution (tableau 5) montrent une saturation : la perte minimale est proche de 0,01 pour tous les réglages entraînés 600 pas, et la plupart atteignent une perte de 1 après environ 59 pas. Les écarts les plus nets concernent la taille de lot 1 (95 pas) et les séquences les plus courtes (72 pas). Avec une exécution par réglage, ces balayages ne permettent pas de classement.

**Tableau 5 — Balayages à une exécution autour de la base (600 pas ; † 300 pas).** Entrée(s) `sweeps`.

| Facteur | Réglage : pas jusqu'à une perte ≤ 1 (CE de référence) |
|---|---|
| Profondeur (couches) | 1 : 59 (0,094) ; 2 : 59 (0,112) ; 4 : 59 (0,151) ; 8† : 54 (0,101) |
| Routage MoE, 7 experts | top-1 : 59 (0,113) ; top-2 : 59 (0,123) |
| Pliage de la repondération c | 3 : 44 (0,062) ; 30 : 44 (0,064) |
| Taille de bloc AttnRes | 4 : 59 (0,098) ; 8 : 59 (0,098) ; 16 : 59 (0,098) |
| Échelles du codec S | 2 : 63 (0,095) ; 3 : 59 (0,127) ; 4 : 59 (0,094) |
| Longueur de séquence (jetons) | 64 : 72 (0,224) ; 128 : 59 (0,094) ; 256 : 50 (0,008) |
| Taille de lot | 1 : 95 (0,094) ; 4 : 59 (0,094) ; 16 : 47 (0,151) |

**Taille de patch.** Un second balayage utilise une seule échelle de codec de taille de patch $P$, une ligne réelle par modalité répétée 16 fois, 600 pas à 10⁻³ et deux graines ; la ligne suivante sert de donnée non vue. La taille de patch a un effet marqué sur la perte d'entraînement (figure, panneau a ; moyennes des 100 derniers pas). Pour le texte, elle est la plus basse à P=3 (0,01) et la plus haute à P=25 (0,17). Pour l'image, elle n'est pas monotone : 0,05 à P=3, 1,68 à P=5, 0,32 à P=9, 0,55 à P=16 et 2,38 à P=25, de façon cohérente sur les deux graines. Les deux meilleures valeurs sont des multiples de la période RGB de trois octets, ce qui suggère un effet d'alignement que cinq tailles ne suffisent pas à établir. La vidéo favorise les petits patchs, le lidar ne montre pas de tendance monotone, et l'audio n'est ajusté à aucune taille (1,4 à 2,0).

L'entropie croisée sous masquage complet, p ~ U(0,1), est très supérieure à la perte d'entraînement (panneau b), car l'entraînement ne masque que p ≤ 0,3 ; elle mesure l'extrapolation à une corruption plus forte plutôt que la mémorisation. Sur la ligne non vue, la perte finale reste au-dessus du plancher unigramme pour toutes les tailles (panneau c).

![Balayage de la taille de patch](./fig_stride_sweep.png)

**Figure — La taille de patch modifie fortement l'ajustement, pas la généralisation (moyennes des graines ; nombres : valeurs finales).** Entrée(s) `stride`. *(Source : [`fig_stride_sweep.pdf`](./fig_stride_sweep.pdf))*

### 5.3 Objectif, optimiseur et curriculum

Modifier l'objectif d'entraînement ou l'optimiseur n'apporte pas de gain clair en mémorisation. Le flow matching, AdamW ajusté, Muon et deux échantillonnages du niveau de bruit ne sont pas clairement séparés de la base sur quatre graines ; sur texte réservé, le flow matching à marche cubique est moins bon. Retirer le curriculum ne cause aucune instabilité, avec une perte de 0,057 ± 0,048 avec et 0,053 ± 0,065 sans (10⁻³). Détails à l'appendice B.

### 5.4 QKV partagé ou séparé : un effet observé sur une exécution et non reproduit

Une première exécution suggérait que désactiver le partage des projections augmente la perte minimale (de 0,227–0,369 à 0,610–0,858). L'écart se referme avec plus de pas ou des données plus variées, et s'inverse quand QKV est gelé (tableau 6). Avec le modèle corrigé, cinq graines donnent 0,0069 ± 0,0002 (partagé) et 0,0068 ± 0,0002 (séparé), en 59 pas dans les deux cas. Les contrôles du tableau 6 sont antérieurs aux corrections, de même que l'égalité entre `vanilla` et `liz2` à 3 000 pas (0,0014 contre 0,0011). À cette échelle, une comparaison exige plusieurs graines, des pas jusqu'au seuil et des contrôles sur le budget de pas et les données.

**Tableau 6 — L'avantage apparent des projections partagées ne survit pas aux contrôles (avant les corrections  sur `configs/ablations/diverse_*.yaml` et variantes).**

| Test | Partagé | Séparé | Issue |
|---|---|---|---|
| 600 pas, 16 phrases identiques | 0,369 | 0,610 | partage en tête |
| 3 000 pas, mêmes données | 0,0011 | 0,0011 | l'écart se referme |
| 63 phrases distinctes, 600 pas | 2,269 | 2,285 | l'écart se referme |
| QKV gelé après le pas 100 | 0,705 | 0,521 | **l'écart s'inverse** |

### 5.5 Mémorisation multimodale

Nous testons ensuite si des lignes de données réelles peuvent être mémorisées, une par modalité puis plusieurs.

**Données.** `keep-it-simple` (Furfaro, 2026b — 640 646 lignes texte) et `keep-it-simple-multimodal` (Furfaro, 2026c — 6 336 lignes) forment environ 882 737 fenêtres de 1 024 jetons, dont la donnée multimodale représente 0,6 % des jetons. Les facteurs d'échelle par défaut découpent un exemple en plusieurs fenêtres ; d'où les facteurs ajustés (tableau 7).

**Tableau 7 — Facteurs ajustés (image 2, vidéo 4, lidar 4, audio 16, contrôle 8) font tenir la plupart des exemples dans une seule fenêtre : jetons par exemple (fenêtres).**

| Modalité | Lignes | Facteurs d'échelle par défaut | Facteurs ajustés |
|---|---|---|---|
| Texte | — | 1 310 (1,9) | 1 310 (1,9) |
| Image + légende | 4 500 | 3 256 (4,0) | 936 (1,2) |
| Audio + légende | 270 | 4 051 (4,0) | 1 052 (2,0) |
| Vidéo + légende | 250 | 4 863 (5,0) | 471 (1,0) |
| Lidar | 216 | 2 412 (3,0) | 605 (1,0) |
| Contrôle | 1 100 | 1 171 (2,0) | 659 (1,0) |

**Un exemple par modalité.** La configuration du notebook (4,1 M) est entraînée sur une ligne réelle par modalité : 300 pas, lot de 1, taux maximal 8×10⁻³ avec décroissance cosinus, p ∈ (ε, 1], poids 1/p replié à 3. Un *facteur d'échelle* est le sous-échantillonnage du tokenizer, pas une échelle du codec. Une exécution est mémorisée sous 0,5 nat ou 10 % de sa perte initiale. Aux facteurs ajustés, les six modalités sont mémorisées, avec corruption par octets aléatoires et `<MASK>`, sur deux graines (avant les corrections : la vidéo seule). Sur tous les facteurs à pleine longueur, seuls les exemples les plus longs d'image et d'audio ne sont pas mémorisés (tableau 12). Recadrés à longueur égale, tous les facteurs sont mémorisés, et l'exception de l'audio au facteur 32 disparaît.

Les facteurs grossiers éliminent aussi davantage de signal : sur cet exemple audio, le signal sous-échantillonné a au plus 0,4 dB de rapport signal-sur-bruit, contre 3,4 à 29,8 dB pour le contrôle. Les entropies croisées ne sont donc pas comparables entre facteurs, et ces tests ne sélectionnent pas un facteur.

**Plus d'exemples.** La mémorisation ralentit quand le nombre de lignes par modalité augmente (figure `fig_memorization_scaling.pdf`, tableau 8). Pour une ou deux lignes les tests saturent : deux lignes texte, ou une ligne texte et une ligne image, partageant une fenêtre descendent sous 0,001 en 300 pas sur trois graines, comme une ligne seule. L'ancien ralentissement dû au partage d'une fenêtre a disparu.

![Plus de lignes par modalité : mémorisation plus lente](./fig_memorization_scaling.png)

**Figure — Plus de lignes par modalité signifie une mémorisation plus lente à passes égales (une graine ; pointillés : $\ln 290$).** Entrée(s) `memscale`. *(Source : [`fig_memorization_scaling.pdf`](./fig_memorization_scaling.pdf))*

**Tableau 8 — CE d'entraînement après environ 300 passes, par nombre de lignes par modalité.**

| Lignes | Fenêtres | Toutes | Texte | Image | Vidéo | Audio |
|---|---|---|---|---|---|---|
| 1 | 2 | 0,002 | 0,003 | 0,001 | 0,003 | 0,001 |
| 2 | 3 | 0,042 | 0,018 | 0,001 | 0,025 | 0,007 |
| 4 | 5 | 0,151 | 0,154 | 0,012 | 0,072 | 0,005 |
| 8 | 11 | 0,429 | 0,422 | 0,448 | 0,071 | 0,086 |

### 5.6 Pilote d'entraînement multimodal

Le pilote renseigne la configuration de l'entraînement sur les jeux complets : comportement de la perte sur des lignes non vues, planning et budget de pas. Un démarrage d'environ 30 pas ne suffit pas à choisir un taux d'apprentissage (tableau 13).

**Courbes d'apprentissage.** Après 400 pas sur 8 lignes par modalité, le modèle corrigé ajuste mieux les lignes d'entraînement qu'avant (de 4,14 à 3,88) et prédit moins bien les lignes non vues (de 4,30 à 4,98, tableau 9). Aucune modalité ne descend sous son plancher unigramme sur les lignes non vues. La perte du contrôle dépasse celle d'une prédiction uniforme ($\ln 290\approx5{,}67$), y compris à l'entraînement ; la cause n'a pas été identifiée. Vu la petite échelle du pilote et l'absence d'ablation par correction sur données réelles, aucune attribution causale n'est faite.

**Tableau 9 — Pas de généralisation : CE au pas 400, moyenne (étendue) sur trois graines, face aux planchers unigramme.** Entrée(s) `curves`.

| Modalité | CE entraînement | CE non vues | Plancher | Plancher, 200 lignes |
|---|---|---|---|---|
| Toutes | 3,88 (3,77–3,99) | 4,98 (4,91–5,02) | — | — |
| Texte | 2,99 (2,95–3,01) | 3,93 (3,90–3,96) | 3,46 | 3,25 |
| Image | 4,62 (4,54–4,69) | 5,46 (5,38–5,53) | 5,40 | 5,08 |
| Vidéo | 4,85 (4,68–5,07) | 5,71 (5,54–5,99) | 5,33 | 5,30 |
| Audio | 3,74 (3,71–3,76) | 4,66 (4,60–4,71) | 4,41 | 4,43 |
| Lidar | 2,97 (2,66–3,30) | 3,40 (3,18–3,66) | 2,91 | 2,88 |
| Contrôle | 6,59 (6,04–6,93) | 7,83 (7,65–8,03) | 5,55 | 5,51 |

**Pilotes GPU (avant les corrections).** Deux exécutions de 1 764 pas sur une RTX 5060 Ti (lot de 32, une graine chacune) comparent la diffusion pure au curriculum (figure `fig_pilots`). La diffusion pure finit plus bas en CE tenu à part (3,97 contre 4,19), principalement via l'image ; donc l'exécution complète est configurée en diffusion seule (`configs/pretrain_full.yaml`). À environ 1,2 s par pas, une epoch (27 582 pas) prend environ neuf heures. Ces exécutions n'ont pas été refaites avec le modèle corrigé, et le pré-entraînement sur les jeux complets n'est pas terminé ; ses résultats ne figurent pas dans cette version.

![Perte d'entraînement du pilote](./fig_pilot_train_loss.png)

![Évaluation du pilote](./fig_pilot_eval.png)

![CE tenue à part par modalité](./fig_pilot_modality_ce.png)

**Figure — Avant les corrections, le curriculum n'apportait aucun bénéfice et coûtait environ un nat sur l'image. Haut : perte d'entraînement et d'évaluation (dépendante de l'étape pour le curriculum). Bas : CE tenue à part par modalité.** *(Sources : [`fig_pilot_train_loss.pdf`](./fig_pilot_train_loss.pdf), [`fig_pilot_eval.pdf`](./fig_pilot_eval.pdf), [`fig_pilot_modality_ce.pdf`](./fig_pilot_modality_ce.pdf))*

**Facteurs d'échelle.** Dans une grille à longueur égale de 50 pas, seul le lidar dépasse le plancher unigramme sur les lignes non vues (de 0,04 à 0,19 nat, une graine) ; les autres modalités surapprennent, et aucun facteur ne peut encore être retenu (tableau 14 et figure de l'appendice C).

## 6. Discussion

**Dimensionnement calculatoire de la cible.** C'est un exercice de conception (Williams, Waterman & Patterson, 2009), pas une mesure. L'entraînement coûte $6N_{\text{act}}D=4{,}5\times10^{18}$ FLOPs pour $D=30$ Md de jetons (Kaplan et al., 2020), avec $D/N_{\text{act}}=1\,200$, bien en dessous de Pythia-14M (Biderman et al., 2023). Appliquer Chinchilla (Hoffmann et al., 2022) ou les lois d'échelle MoE (Ludziejewski et al., 2025 ; Abnar et al., 2025) à 25 M de paramètres actifs serait une extrapolation. Un micro-lot touche presque tous les experts ; le plus petit atteignant le point de crête $\mathcal{I}^{\ast}$ (bf16) vérifie :

Équation (3) — $T_{\min} = \dfrac{N_{\text{total}}}{N_{\text{act}}}\,\mathcal{I}^{\ast}$.

Avec les chiffres des fournisseurs (NVIDIA, 2018 ; NVIDIA, 2020 ; NVIDIA, 2022), cela donne $T_{\min}\approx$ 1,6 k–2,4 k jetons (T4, A100, H100) contre 200–300 pour un modèle dense : la sparsité n'est pas gratuite sur du matériel limité en mémoire. Seul le trafic de poids est compté.

**Vers un modèle fondationnel.** Aucun résultat ici ne soutient la généralisation, et les corrections qui accélèrent la mémorisation ne l'apportent pas. L'hypothèse est que le débruitage augmente les données par de nombreuses corruptions : les modèles de langage à diffusion peuvent mieux exploiter du texte répété que les autorégressifs (Prabhudesai et al., 2025 ; Ni et al., 2025), même si la cause peut être le masquage aléatoire lui-même (Gao et al., 2025). Ces résultats concernent du texte à plus grande échelle.

**Limitations.** Le bénéfice du codec sur un tokenizer ou sans codec n'est pas mesuré. Modèles minuscules ; mémorisation sur une phrase ou quelques lignes ; balayages à une seule exécution ; une graine pour les grilles d'échelles et les pilotes GPU ; métrique fondée sur le minimum d'une perte bruitée ; exécutions QKV et balayages précoces non reproductibles au bit ; aucun modèle baseline. Les tests de mémorisation montrent chaque phrase ou ligne à un seul alignement ; ils ne distinguent donc pas la reconnaissance du contenu du rappel de ce qui se trouve à chaque position.

**Travaux futurs.** (i) terminer le pré-entraînement, avec perte tenue à part par modalité face à des baselines triviaux, et trancher entre tête liée et non liée sur données réelles ; (ii) une comparaison en bits par octet avec Pythia-14M (Biderman et al., 2023) et un modèle autorégressif sur les mêmes données, rapportant paramètres totaux, actifs et non-embedding ; (iii) des balayages semés et un contrôle du curriculum sur données diverses ; (iv) un débit mesuré en fonction de la taille du micro-lot pour tester l'équation (3) ; (v) l'exploration par étapes des autres réglages d'entraînement.

## 7. Conclusion

Un codec lisant les octets à plusieurs tailles de patchs, placé autour de backbones parallèles, peut être optimisé à très petite échelle. Avec les trois corrections, des exemples courts de chaque modalité sont mémorisés assez vite pour saturer les tests, ce qui établit seulement que le modèle est entraînable. Le pilote ne montre aucune généralisation, et la mémorisation plus rapide s'accompagne d'une perte plus élevée sur données non vues. L'étape suivante est de terminer le pré-entraînement et de le comparer à des baselines.

## Code et reproductibilité

Le code, les configurations et les logs sont dans le dépôt. Chaque expérience est déclarée comme une entrée de `configs/paper_v3.yaml`, citée dans les légendes ; les autres entrées sont `curriculum`, `optimizers`, `overfit_modality`, `overfit_text_crop` et `memiso`. Chaque entrée fixe les réglages du modèle, le protocole et les graines, et se lance avec le moteur de grille du dépôt. Le fichier a été écrit après les runs pour consigner leurs réglages ; les pilotes GPU utilisent `configs/pretrain_full.yaml`. Résultats dans `docs/experiments/results/` ; ceux de la version précédente dans `docs/experiments/v2/`.

---

## Appendice A — Algorithmes

Codec (algorithme 2), agrégation résiduelle (algorithme 3), gate mémoire (algorithme 4) et pas d'entraînement (algorithme 5).

**Algorithme 2 — PyramidalCodec, mode « conv » : encoder, backbone par échelle, décoder.** Entrée : $x\in\mathbb{R}^{B\times L\times d}$ ; tailles de patchs $p_1,\ldots,p_S$ ; backbones $f_1,\ldots,f_S$.
1. $h \leftarrow x+\mathrm{Mixer}_{\mathrm{pre}}(x)$ *(mélange de canaux partagé, calculé une fois)*
2. Pour $s=1$ à $S$ :
   - $h_s \leftarrow \mathrm{GroupedConv1d}(\mathrm{PadToMultiple}(h, p_s);\ \mathrm{kernel}=\mathrm{stride}=p_s)$
   - $z_s \leftarrow h_s+\mathrm{Mixer}_s(h_s)$ *($\lceil L/p_s\rceil$ positions)*
   - $\tilde z_s \leftarrow f_s(z_s)$ *(positions actives seules, choisies par le routeur d'échelles)*
   - $v_s \leftarrow \mathrm{ConvTranspose1d}(\tilde z_s)$ ; $u_s \leftarrow \mathrm{Trim}_L(v_s+\mathrm{Mixer}'_s(v_s))$
3. Retourner $\mathrm{Linear}_{Sd\to d}(\mathrm{RMSNorm}(\mathrm{concat}(u_1,\ldots,u_S)))$

**Algorithme 3 — Avant-propagation Block-AttnRes (backbone).** Entrée : embedding $x_0$ ; couches $f_1,\dots,f_L$ ; taille de bloc $S$ ; poids appris $w_i\in\mathbb{R}^d$ par agrégateur.
1. $\mathrm{completed}\leftarrow[\ ]$ ; $\mathrm{partial}\leftarrow\mathrm{None}$ ; $\mathrm{count}\leftarrow 0$
2. Pour $i=1,\dots,L$ :
   - $\mathrm{sources}\leftarrow[x_0]\cup\mathrm{completed}\cup(\{\mathrm{partial}\}\ \text{si non None})$
   - $V\leftarrow\mathrm{stack}(\mathrm{sources})$ ; $K\leftarrow\mathrm{RMSNorm}(V)$
   - $h\leftarrow\sum_{\mathrm{sources}}\mathrm{softmax}(w_i^{\top}K)\cdot V$ *(softmax sur les sources)*
   - $x_i \leftarrow f_i(h)$
   - $\mathrm{partial}\leftarrow x_i$ si partial est None sinon $\mathrm{partial}+x_i$ ; $\mathrm{count}\mathrel{+}=1$
   - Si $\mathrm{count}=S$ : $\mathrm{completed.append}(\mathrm{partial})$ ; $\mathrm{partial}\leftarrow\mathrm{None}$ ; $\mathrm{count}\leftarrow 0$
3. Retourner $\mathrm{RMSNorm}(x_L)$

**Algorithme 4 — Gate mémoire, appliqué par (échelle, couche DeltaNet).** Entrée : état nul $s_0\in\mathbb{R}^{B\times D}$ ; banque $M\in\mathbb{R}^{n\times D}$ d'états antérieurs aplatis.
1. Si $n=0$ : retourner $s_0$. Sinon si $n=1$ : retourner $M_1$ diffusé sur $B$ lignes.
2. $q \leftarrow \mathrm{Linear}_{D\to r'}(s_0)$ ; $K \leftarrow [q;\ \mathrm{Linear}_{D\to r'}(M)]$
3. $o \leftarrow \mathrm{MultiheadAttention}_{h=1}(q, K, K)$
4. Retourner $\mathrm{Linear}_{r'\to D}(o)$

**Algorithme 5 — Pas d'entraînement de débruitage (`compute_loss`).** Entrée : lot $x_0$, longueurs de prompt, masque de remplissage ; valeurs de planning $(p_{\max}^{(t)}, \alpha^{(t)})$ ; pliage $c$.
1. $p_b \leftarrow \epsilon + (p_{\max}^{(t)}-\epsilon)\,u_b$, avec $u_b\sim U(0,1)$ *(un taux par ligne)*
2. $m \leftarrow \mathrm{Bernoulli}(p_b)$ restreint aux positions non-prompt et non-remplissage
3. $x_t \leftarrow x_0$ avec $x_t[m] \leftarrow$ jetons tirés uniformément dans le vocabulaire
4. Si $u<0{,}5$, $u\sim U(0,1)$ : $\hat y \leftarrow \mathrm{stopgrad}(\mathrm{model}(x_t))$ ; ajouter $\mathrm{softmax}(\hat y)E$ aux embeddings
5. $\mathrm{logits} \leftarrow \mathrm{model}(x_t,\ \mathrm{logits\_mask}=m)$ *(ne projeter que les positions masquées)*
6. $\ell_i \leftarrow \mathrm{CE}(\mathrm{logits}_i, x_{0,i})\cdot\min(c,\ 1+\alpha^{(t)}(1/p_{b(i)}-1))$
7. Retourner $\mathrm{mean}_i\,\ell_i$ *(+ CE famille d'octets quand les identifiants de famille sont présents)*

## Appendice B — Objectif d'entraînement et optimiseur

Protocole : 1 800 pas sur une phrase, quatre graines appariées, taux d'apprentissage 10⁻³ et 8×10⁻³, comparés sur une entropie croisée simple commune.

**Flow matching** (non pondéré, marche linéaire ou cubique) n'est pas séparé du contrôle pondéré par 1/p sur données mémorisées : différences appariées de −0,040 ± 0,067 et −0,017 ± 0,053. Sur 24 passages tenus à part (48 d'entraînement, 1 000 pas), la marche linéaire égale le contrôle (+0,007 ± 0,024) et la cubique est moins bonne sur toutes les graines (+0,275 ± 0,038). Toutes les valeurs tenues à part dépassent une référence unigramme indicative (3,446 nats). Seul le taux 10⁻³ a été relancé.

**Tableau 10 (annexe B) — Le flow matching n'apporte aucun gain clair (moyenne ± écart-type, quatre graines, taux 10⁻³).** Entrée(s) `flow`, `heldout`.

| Bras | Sous-ensemble mémorisé | Passages tenus à part |
|---|---|---|
| Pondéré 1/p (contrôle) | 0,053 ± 0,065 | 3,685 ± 0,102 |
| Flow matching, marche linéaire | 0,012 ± 0,017 | 3,691 ± 0,083 |
| Flow matching, marche cubique | 0,036 ± 0,029 | 3,959 ± 0,113 |

**Optimiseur et échantillonnage de bruit.** Un balayage à deux graines retient 8×10⁻³ pour AdamW et Muon, et 3,2×10⁻², le bord de la grille, pour AdamW ajusté. Ce dernier finit plus bas sur les quatre graines d'environ un écart-type ; nous ne le jugeons pas concluant.

**Tableau 11 (annexe B) — Aucun réglage n'est clairement meilleur (1 800 pas).** Entrée(s) `optimizers_final`.

| Bras | Graines | CE de référence (moyenne ± écart-type) | Différence appariée à AdamW |
|---|---|---|---|
| AdamW | 4 | 0,079 ± 0,053 | — |
| AdamW (betas 0,9/0,95, decay 0,1, warmup) | 4 | 0,024 ± 0,038 | −0,055 ± 0,052 (inférieur sur 4/4) |
| Muon sur les matrices du backbone | 4 | 0,067 ± 0,071 | −0,013 ± 0,060 (inférieur sur 3/4) |
| t stratifié | 4 | 0,053 ± 0,046 | −0,026 ± 0,054 (inférieur sur 2/4) |
| t antithétique | 4 | 0,068 ± 0,047 | −0,011 ± 0,082 (inférieur sur 2/4) |

## Appendice C — Résultats détaillés

**Tableau 12 (annexe C) — Un exemple par facteur d'échelle à pleine longueur (octets aléatoires, une graine, 300 pas) ; gras : mémorisé. 0,00 : sous 0,005.**

| Modalité | Facteur : CE finale | | | | | |
|---|---|---|---|---|---|---|
| Image | 1 : 1,32 | **2 : 0,00** | **3 : 0,00** | **4 : 0,00** | **6 : 0,00** | |
| Vidéo | **2 : 0,00** | **3 : 0,00** | **4 : 0,00** | **6 : 0,00** | **8 : 0,00** | |
| Lidar | **1 : 0,11** | **2 : 0,46** | **4 : 0,00** | **8 : 0,00** | | |
| Audio | 8 : 2,18 | **16 : 0,00** | **32 : 0,00** | **64 : 0,00** | | |
| Contrôle | **2 : 0,42** | **4 : 0,30** | **8 : 0,00** | **16 : 0,00** | **32 : 0,00** | **64 : 0,00** |

![À longueur égale presque tous les facteurs sont mémorisés](./fig_overfit_heatmap.png)

**Figure — La longueur de l'exemple limite la mémorisation : à pleine longueur (a) les plus longs ne sont pas ajustés ; à longueur égale (b) tous les facteurs le sont. Une graine, octets aléatoires.** Entrée(s) `overfit_scale`, `overfit_equal`. *(Source : [`fig_overfit_heatmap.pdf`](./fig_overfit_heatmap.pdf))*

**Tableau 13 (annexe C) — Démarrage bref sur lignes réelles (33 pas, deux graines) : CE tenue à part, moyenne (écart entre graines), et CE d'entraînement.** Entrée(s) `lr_seeds`. *(Aussi cité en §5.6.)*

| Taux d'apprentissage | CE tenue à part : moyenne (écart) | texte | image | vidéo | audio | lidar | contrôle |
|---|---|---|---|---|---|---|---|
| 0,001 | 5,02 (0,00) | 4,56 | 5,68 | 5,60 | 5,37 | 4,46 | 5,86 |
| 0,003 | 4,84 (0,16) | 3,86 | 5,94 | 5,83 | 5,48 | 4,64 | 6,35 |
| 0,008 | 4,91 (0,07) | 3,63 | 6,30 | 6,04 | 5,38 | 5,35 | 7,08 |

**Tableau 14 (annexe C) — Seul le lidar dépasse le plancher après 50 pas (longueur égale, une graine ; plancher ajusté sur les jetons d'entraînement ou sur au plus 200 autres lignes).** *(Aussi cité en §5.6.)*

| Modalité | Facteur | Jetons/ligne | CE pas 50 : entraînement | CE pas 50 : non vues | Plancher : entraînement | Plancher : 200 lignes | Gain : entraînement | Gain : 200 lignes |
|---|---|---|---|---|---|---|---|---|
| Image | 1 | 116 | 1,73 | 7,00 | 5,68 | 5,48 | −1,32 | −1,52 |
| Image | 2 | 116 | 1,69 | 6,87 | 5,53 | 5,46 | −1,33 | −1,41 |
| Image | 3 | 116 | 1,62 | 6,93 | 5,54 | 5,47 | −1,40 | −1,47 |
| Image | 4 | 116 | 1,60 | 6,96 | 5,55 | 5,41 | −1,41 | −1,55 |
| Image | 6 | 116 | 1,76 | 7,12 | 5,63 | 5,41 | −1,49 | −1,71 |
| Vidéo | 2 | 62 | 0,81 | 6,70 | 5,00 | 4,74 | −1,70 | −1,96 |
| Vidéo | 3 | 62 | 0,98 | 6,68 | 5,11 | 4,83 | −1,57 | −1,85 |
| Vidéo | 4 | 62 | 0,99 | 6,55 | 5,27 | 5,10 | −1,28 | −1,45 |
| Vidéo | 6 | 62 | 0,91 | 6,81 | 5,29 | 5,20 | −1,52 | −1,61 |
| Vidéo | 8 | 62 | 1,33 | 6,54 | 5,28 | 5,18 | −1,26 | −1,36 |
| Lidar | 1 | 308 | 1,57 | 2,55 | 2,71 | 2,65 | +0,15 | +0,10 |
| Lidar | 2 | 316 | 1,61 | 2,65 | 2,76 | 2,69 | +0,10 | +0,04 |
| Lidar | 4 | 316 | 1,69 | 2,71 | 2,86 | 2,80 | +0,15 | +0,09 |
| Lidar | 8 | 308 | 1,60 | 2,79 | 2,98 | 2,92 | +0,19 | +0,13 |
| Audio | 8 | 257 | 1,41 | 6,69 | 4,88 | 4,74 | −1,81 | −1,95 |
| Audio | 16 | 257 | 1,86 | 6,45 | 4,69 | 4,59 | −1,75 | −1,86 |
| Audio | 32 | 255 | 1,56 | 6,48 | 4,48 | 4,41 | −1,99 | −2,07 |
| Audio | 64 | 253 | 1,72 | 6,04 | 4,38 | 4,30 | −1,66 | −1,74 |
| Contrôle | 2 | 70 | 1,31 | 7,54 | 5,74 | 5,54 | −1,81 | −2,01 |
| Contrôle | 4 | 70 | 1,26 | 7,85 | 5,72 | 5,52 | −2,13 | −2,33 |
| Contrôle | 8 | 70 | 1,31 | 7,79 | 5,71 | 5,52 | −2,08 | −2,27 |
| Contrôle | 16 | 70 | 1,19 | 7,65 | 5,66 | 5,51 | −1,99 | −2,14 |
| Contrôle | 32 | 70 | 1,16 | 7,66 | 5,63 | 5,52 | −2,03 | −2,14 |
| Contrôle | 64 | 66 | 0,96 | 7,71 | 5,70 | 5,49 | −2,02 | −2,22 |

![Gain par modalité et facteur](./fig_scale_grid.png)

**Figure — Seul le lidar dépasse le plancher unigramme sur les lignes non vues (bleu) ; les autres modalités non (rouge). Entrée `scale_grid`.** *(Source : [`fig_scale_grid.pdf`](./fig_scale_grid.pdf))*

---

*Fin de la traduction. Source : [`kairos_paper.tex`](./kairos_paper.tex).*
