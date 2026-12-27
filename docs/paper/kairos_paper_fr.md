# KairosFM : Vers un modèle fondationnel au niveau des octets pour chaque modalité

**Envelopper les backbones parallèles dans un codec pyramidal : vérifications de bonne santé à très petite échelle**

Fabien Furfaro — Code et configurations : <https://github.com/fabienfrfr/Kairos>
Décembre 2026

*Traduction française du fichier [`kairos_paper.tex`](./kairos_paper.tex). Les citations sont données auteur–année ; la bibliographie complète figure dans [`kairos_references.bib`](./kairos_references.bib).*

---

## Résumé

**Contexte.** Les modèles de langage s'appuient généralement sur un tokenizer subword, qui les relie au texte seul. Kairos lit des octets bruts provenant de six modalités et laisse un PyramidalCodec appris les grouper : il encode la séquence en vues parallèles à plusieurs tailles de patchs, exécute un backbone de type Transformer dessus, puis décode vers les octets. Le backbone combine un DeltaNet à gating bidirectionnel et une attention fenêtrée avec des experts mixtes (MoE) creux, et est entraîné par débruitage. Nous demandons si cet assemblage optimise avant de demander s'il est utile.

**Méthodes.** Tests de mémorisation semés sur une phrase répétée (2–8 M de paramètres), puis, sur des lignes réelles (3,8 M de paramètres), mémorisation d'un exemple par modalité et un bref pilote d'entraînement multimodal.

**Résultats.** Les variantes du codec, qui diffèrent aussi par leur taille, produisent les écarts les plus importants : après 600 pas, la perte minimale moyenne passe de 0,017 (patch, 4,9 M de paramètres) à 0,273 (convolution depthwise, 2,0 M). L'attention hybride n'est pas séparable de l'attention fenêtrée seule. Des exemples courts de chaque modalité peuvent être mémorisés (à l'exception de l'audio à un facteur d'échelle près). Dans le pilote, les lignes non vues restent proches d'un prédicteur unigramme.

**Conclusions.** L'implémentation optimise. Ces vérifications ne montrent ni généralisation ni supériorité sur les modèles basés sur des tokenizers ; le dimensionnement 200 M/25 M est analytique.

---

![Flux de données et d'entraînement de Kairos](./kairos_architecture.png)

**Figure (ouverture) — Flux de données et d'entraînement de Kairos. Chaque modalité devient un unique flux d'octets (§3.1) ; un seul mécanisme de masquage sert les trois étapes du curriculum.** *(Source : [`kairos_architecture.pdf`](./kairos_architecture.pdf))*

## 1. Introduction

Les petits modèles de langage (Liu et al., 2024 ; Allal et al., 2025 ; Gemma Team, 2025) sont souvent entraînés bien au-delà du ratio Chinchilla (Hoffmann et al., 2022) pour réduire le coût d'inférence. Lorsque l'entraînement se déroule sur une seule machine locale, le coût d'entraînement compte aussi. Kairos combine trois leviers d'efficience : un mélange de séquence sous-quadratique, par attention fenêtrée (Beltagy et al., 2020 ; Jiang et al., 2023), modèles à espace d'états (Gu & Dao, 2023) et règle du delta (Yang et al., 2024a, 2024b) ; des MoE creux (Shazeer et al., 2017 ; Fedus et al., 2022 ; Dai et al., 2024 ; DeepSeek-AI, 2024) ; et une diffusion discrète (Austin et al., 2021 ; Lou, Meng & Ermon, 2023 ; Sahoo et al., 2024 ; Nie et al., 2025), qui généralise la modélisation masquée (Devlin et al., 2019). Il abandonne également le tokenizer subword (Xue et al., 2022 ; Yu et al., 2023 ; Pagnoni et al., 2024), étendant à six modalités une idée explorée d'abord sur deux (Furfaro, 2024).

**Question de recherche :** cette combinaison peut-elle conduire la perte de débruitage d'une chaîne d'octets fixe vers près de zéro, et quels choix de conception changent sa vitesse ? La mémorisation est nécessaire, non suffisante.

**Réponse brève :** oui, sur les tâches de mémorisation. Les variantes du codec changent le plus la vitesse ; plusieurs autres choix ne montrent aucun effet mesurable, et la généralisation n'est pas encore démontrée.

**Contributions :**

1. Un PyramidalCodec qui enveloppe des backbones parallèles et constitue l'interface unique entre les octets bruts et eux (§3.2).
2. L'architecture, spécifiée à partir de son implémentation (figure d'ouverture, §3).
3. Des tests de convergence semés sur le codec, l'attention et les choix d'entraînement, ainsi que des tests d'un exemple par modalité et par facteur d'échelle (§5).
4. Un cas où un effet clair obtenu sur une seule exécution ne survit pas aux contrôles (§5.3).

## 2. Travaux connexes

**Attention efficace.** L'attention pleine (Vaswani et al., 2017) est quadratique. Kairos exécute une règle du delta à gating (Yang et al., 2024a, 2024b) et une fenêtre glissante (Beltagy et al., 2020 ; Jiang et al., 2023) avec embeddings rotatifs (Su et al., 2024), toutes deux bidirectionnelles, couplées par des projections partagées comme dans TPTT (Furfaro, 2025). L'attention à groupes de requêtes (Ainslie et al., 2023) est prise en charge mais non exercée.

**Modèles au niveau des octets et hiérarchiques.** ByT5 (Xue et al., 2022) supprime le tokenizer subword. MegaByte (Yu et al., 2023) et le Byte Latent Transformer (Pagnoni et al., 2024) regroupent des octets en patchs ; les Hourglass Transformers (Nawrot et al., 2022) raccourcissent puis réétendent la séquence, et Perceiver-IO (Jaegle et al., 2021) lit des entrées brutes vers un tableau latent. Kairos traite au contraire plusieurs échelles de patchs d'une même séquence en parallèle ; contrairement au Next-Concept Modeling (Kumbong et al., 2026), il ne les quantifie pas.

**Diffusion, flow matching et entraînement.** La corruption suit la transition uniforme du D3PM (Austin et al., 2021), le poids de perte suit MDLM (Sahoo et al., 2024), avec autoconditionnement (Chen, Zhang & Hinton, 2022). C'est aussi une marche du flow matching discret (Gat et al., 2024) ; les modèles de langage à flow matching continu (Hu et al., 2026 ; Chen et al., 2026 ; Lee et al., 2026) ne sont pas utilisés ici. Nous testons Muon (Jordan et al., 2024 ; Liu et al., 2025) et des tirages structurés de niveau de bruit, liés au diffusion par blocs (Arriola et al., 2025).

**Mémoire et résidus.** La mémoire récurrente a été transportée à travers des segments (Dai et al., 2019), apprise au moment du test (Behrouz, Zhong & Mirrokni, 2025) et greffée dans des transformers (Furfaro, 2025) ; Kairos ne fait que gater l'état initial du DeltaNet. Les sommes résiduelles fixes (He et al., 2016) sont remplacées par Block-AttnRes (Kimi Team, 2026).

**Directions connexes non utilisées ici.** Qwen3.8-Flash-Next (Qwen Team, 2026) combine trois d'entre elles. La *mémoire n-gramme* effectue une recherche d'embeddings dans le contexte local (Roy et al., 2022 ; Cheng et al., 2026), un homologue fondé sur des tables du regroupement que notre codec apprend. Son *residu à gating* élargit le flux résiduel en quatre branches, s'appuyant sur les Hyper-Connections (Zhu et al., 2024 ; Xie et al., 2025) et le gating élément par élément (Qiu et al., 2025) ; ses auteurs rapportent une perte au niveau du Full AttnRes et légèrement inférieure au Block-AttnRes. La *prédiction multi-jetons* (Stern, Shazeer & Uszkoreit, 2018 ; Gloeckle et al., 2024) entraîne plusieurs jetons futurs à la fois. Kairos n'implémente aucune des trois.

**Positionnement.** Notre contribution principale est le PyramidalCodec. Des modèles de langage multi-échelles existent : Subramanian et al. (2020) apprennent des représentations textuelles à plusieurs échelles, et MegaByte regroupe des octets en patchs. Le codec s'en distingue par sa conception : il lit un flux d'octets multimodal comme des vues parallèles, enveloppe un backbone autour de chaque échelle, achemine chaque modalité vers un sous-ensemble d'échelles et les fusionne à nouveau en octets. Nous n'avons connaissance d'aucun antérieur combinant cette architecture, même s'il n'y a pas eu de recherche systématique dans la littérature. Les autres composants sont assemblés à partir des travaux ci-dessus, avec un gate mémoire inter-sessions comme addition secondaire.

## 3. Modèle

Le pseudo-code du codec, de l'agrégation résiduelle, du gate mémoire et du pas d'entraînement figure à l'appendice A.

### 3.1 Tokenizer multimodal au niveau des octets

Le tokenizer hérite de ByT5 (Xue et al., 2022) : un vocabulaire unique de 290 entrées (3 identifiants spéciaux, 256 valeurs d'octet, 31 marqueurs) sert toutes les modalités (tableau 1). Les segments sont enveloppés dans des délimiteurs de modalité et de canal. Chaque position porte aussi un identifiant de modalité, qui pilote le routeur du codec, et un identifiant de famille d'octets nommant son plan d'octets (18 identifiants). Un flottant $x\in[\ell,u]$ devient $n=2$ octets big-endian (équation 1) ; les plages fixes évitent le besoin d'en-têtes, et le sous-échantillonnage éventuel avant quantification est avec perte.

Équation (1) — quantification :

$$q=\Big\lfloor \text{clip}\Big(\frac{x-\ell}{u-\ell},\,0,\,1\Big)\,(256^{n}-1)\Big\rfloor,\qquad b_k=\Big\lfloor q/256^{\,n-1-k}\Big\rfloor \bmod 256,$$

**Tableau 1 — Sérialisation des octets par modalité (`kairos/tokenizer.py`) ; le format contrôle suit Furfaro (2024).**

| Modalité | Sérialisation des octets | Marqueurs | Familles |
|---|---|---|---|
| Texte | octets UTF-8 | aucun | 1 |
| Image | octets R, G, B entrelacés, ligne par ligne | `<ENDLINE>` par ligne | 3 |
| Vidéo | trames d'image en séquence | `<ENDLINE>`, `<ENDFRAME>` | 3 (partagées) |
| Audio | plans à 2 octets d'échantillons sous-échantillonnés | `<TICK>` toutes les 16 000 unités | 2 |
| Lidar | (x, y, z, intensité), 2 octets chacun | `<PTSEP>` tous les 32 points | 8 |
| Contrôle | action et état, 2 octets chacun, entrelacés | `<OBS>` pour l'état seul | 4 |

### 3.2 PyramidalCodec : une architecture autour de backbones parallèles

L'approche principale est la suivante : lire la même séquence à plusieurs niveaux d'échelle — sur le schéma (`kairos_codec.pdf`), 27 octets sont lus comme 9 groupes de 3 et comme 3 groupes de 9, puis les vues sont fusionnées pour prédire chaque octet. La sérialisation des octets ci-dessus n'a pas de vocabulaire appris : regrouper des octets en unités plus grandes (le rôle du tokenizer subword) est appris à l'intérieur du réseau — le codec se branche après l'embedding d'octet, enveloppe un backbone Transformer par échelle et décode à nouveau vers les octets en sortie. Un embedding d'octet et ce codec remplacent donc les tokenizers, embeddings et encodeurs/décodeurs par modalité d'un pipeline multimodal classique. Aucun baseline sans tokenizer ni sans codec n'est encore comparé ; son bénéfice reste à démontrer. La perte du codec est la seule variable comparée dans le tableau 3. L'idée est de lire une même phrase à plusieurs niveaux de zoom : sur la figure ci-dessous (`kairos_codec.pdf`), 27 octets sont vus comme 9 groupes de 3 et comme 3 groupes de 9, puis les vues sont fusionnées pour prédire chaque octet. La sérialisation des octets ci-dessus n'a pas de vocabulaire appris. Regrouper des octets en unités plus larges — le rôle du tokenizer subword — est appris à l'intérieur du réseau : le codec se branche après l'embedding des octets, enveloppe un backbone de type Transformer par échelle, et décode à nouveau vers les octets en sortie. Un embedding d'octet et ce codec remplacent donc les tokenizers, embeddings et encodeurs/décodeurs par modalité d'un pipeline multimodal classique. Aucun baseline sans tokenizer ni sans codec n'est encore comparé ; son bénéfice reste à démontrer.

Les embeddings de jeton et de famille sont fusionnés linéairement ; la tête de sortie liée prédit les deux. Le codec (figure ci-dessous) construit $S$ vues avec des tailles de patchs $p_s=\text{stride}^s$. Un mixer bas-rang partagé ($r=\max(8,d/4)$) est suivi, par échelle, d'une convolution groupée à pas (depthwise par défaut), ou en mode `patch` d'un seul `Linear` lié. Chaque échelle passe par son propre backbone ou par un backbone partagé, et un routeur envoie chaque modalité vers un sous-ensemble d'échelles. Les échelles décodées sont concaténées puis fusionnées.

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

Trois échelles sont tenues à part (tableau 2). Les ablations lancent `kairos overfit` sur `configs/ablations/` (`kairos==0.4.1.dev46`, `torch==2.14.0`, CPU) : 16 copies d'une phrase de 440 octets coupée à 128 jetons, lot de 4, 600 pas, $p_{\max}=0{,}3$, sans repondération, fenêtre $w=128$ (globale à l'échelle la plus fine). *Perte min.* est la plus basse perte d'entraînement par pas. Données d'entraînement et d'évaluation coïncident : cela mesure la vitesse de mémorisation. Les graines sont 0, 1, 2 ou plus ; ± est l'écart-type de l'échantillon.

**Tableau 2 — Les trois échelles.** Les résultats d'ablation ne se transfèrent pas automatiquement à la configuration du notebook (`notebook/kairos_pretraining.py`) ; la cible n'a jamais été instanciée.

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
| N_total | 1,98 M | 3,82 M (mesuré) | 200 M |
| N_act | N_total | 1,31 M (N_total − 2,51 M, équation 2) | 25 M |
| Données d'entraînement | 16 phrases identiques, 600 pas | vérifications de bonne santé | 30 Md de jetons (budget) |

## 5. Résultats

Les résultats répondent dans l'ordre à quatre questions : quels choix de conception comptent (§5.1, §5.2), un effet clair peut-il être cru (§5.3), les données réelles peuvent-elles être mémorisées (§5.4), et que se passe-t-il lors d'un premier entraînement multimodal (§5.5).

### 5.1 Codec et attention

**À retenir : la variante du codec change le plus la vitesse de mémorisation.** Le classement (tableau 3) est le même sur toutes les graines, mais les codecs les plus rapides ont aussi plus de paramètres. `liz2` et SWA seul ne sont pas séparables : `liz2` est inférieur sur trois graines sur cinq. Les balayages à une seule exécution (tableau 4) sont indicatifs seulement : la dispersion entre graines est grande, et les séquences plus longues contiennent plus de copies de la phrase pour s'en déduire par le contexte.

**Tableau 3 — Les variantes du codec diffèrent le plus, en vitesse et en taille ; 8 canaux par groupe est le compromis utilisé par le notebook (graines 0–4, ou 0–2 pour les deux plus gros ; 600 pas ; `docs/experiments/ablations_codec_attention.md`, §12).**

| Configuration | Graines | Perte min. (moyenne ± écart-type) | Moyenne des 100 derniers pas | Pas jusqu'à ≤ 1 | Paramètres |
|---|---|---|---|---|---|
| `liz2`, codec depthwise (base) | 5 | 0,273 ± 0,309 | 0,387 | 232 | 1,98 M |
| `vanilla` (SWA seul), codec depthwise | 5 | 0,336 ± 0,177 | 0,607 | 273 | 1,81 M |
| Codec `conv`, 8 canaux par groupe | 5 | 0,054 ± 0,018 | 0,067 | 178 | 2,50 M |
| Codec `conv`, dense (64 canaux par groupe) | 3 | 0,024 ± 0,001 | 0,028 | 112 | 8,10 M |
| Codec `patch` (un `Linear` par échelle) | 3 | 0,017 ± 0,001 | 0,019 | 86 | 4,93 M |

**Tableau 4 — Balayages à une exécution unique, perte min. †300 pas.**

| Facteur (configuration de base) | Perte min. par réglage (exécution unique) |
|---|---|
| Profondeur n_layers (`liz2` base) | 1 : 0,227 ; 2 : 0,843 ; 4 : 0,368 ; 8† : 1,228 |
| Routage MoE, 7 experts | top-1 : 0,281 ; top-2 : 0,272 |
| Pliage de la repondération c (régime diffusion, `conv`, 8 canaux par groupe) | c=3 : 0,139 ; c=30 : 0,249 |
| Taille de bloc AttnRes (4 couches) | 4 : 0,386 ; 8 : 0,386 ; 16 : 0,386 |
| Échelles du codec S | 2 : 0,430 ; 3 : 0,308 ; 4 : 0,227 |
| Longueur de séquence (jetons) | 64 : 1,129 ; 128 : 0,227 ; 256 : 0,035 |
| Taille de lot | 1 : 0,890 ; 4 : 0,227 ; 16 (ensemble entier) : 0,032 |

### 5.2 Objectif, optimiseur et curriculum

**À retenir : changer la manière dont le modèle est entraîné n'apporte aucun gain mesurable en mémorisation.** Le flow matching, deux autres réglages d'optimiseur (AdamW ajusté, Muon) et deux échantillonnages de niveau de bruit ne sont pas séparés de la base sur quatre graines. Sur texte réservé, le flow matching est moins bon. Le curriculum ne montre aucun bénéfice et son absence ne cause aucune instabilité : 0,126 ± 0,102 avec contre 0,140 ± 0,099 sans à 10⁻³, et 0,067 ± 0,099 contre 0,082 ± 0,106 à 8×10⁻³. Une exécution de 12 pas ne peut pas séparer les variantes du gate mémoire. Détails à l'appendice B.

### 5.3 QKV partagé ou séparé : un effet obtenu sur une seule exécution qui s'évanouit

Désactiver le partage a d'abord relevé la perte min. de 0,227–0,369 à 0,610–0,858. Plus de pas ou des données plus diversifiées referment l'écart, et figer QKV l'inverse (tableau 5). Cinq exécutions semées donnent 0,273 ± 0,309 (partagé) contre 0,179 ± 0,098 (séparé) : pas de réplication. De même, `vanilla` égale `liz2` à 3 000 pas (0,0014 contre 0,0011). Avant de lire une comparaison à très petite échelle, utilisez plusieurs graines, des pas jusqu'au seuil et des contrôles sur le budget de pas et les données.

**Tableau 5 — L'avantage apparent des projections partagées ne survit pas aux contrôles (`docs/experiments/ablations_codec_attention.md`, §7).**

| Test | Partagé | Séparé | Issue |
|---|---|---|---|
| 600 pas, 16 phrases identiques | 0,369 | 0,610 | partage en tête |
| 3 000 pas, mêmes données | 0,0011 | 0,0011 | l'écart se referme |
| 63 phrases distinctes, 600 pas | 2,269 | 2,285 | l'écart se referme |
| QKV gelé après le pas 100 | 0,705 | 0,521 | **l'écart s'inverse** |

### 5.4 Mémorisation multimodale

Le réseau peut-il apprendre par cœur des lignes réelles de chaque modalité, une par une puis ensemble ?

**Données.** `keep-it-simple` (Furfaro, 2026b — 640 646 lignes texte) et `keep-it-simple-multimodal` (Furfaro, 2026c — 6 336 lignes) forment environ 882 737 fenêtres de 1 024 jetons, dont la donnée multimodale représente 0,6 % des jetons. Les facteurs d'échelle par défaut découpent un exemple en plusieurs fenêtres ; d'où les facteurs ajustés (tableau 6).

**Tableau 6 — Facteurs ajustés (image 2, vidéo 4, lidar 4, audio 16, contrôle 8) font tenir la plupart des exemples dans une seule fenêtre : jetons par exemple (fenêtres).**

| Modalité | Lignes | Facteurs d'échelle par défaut | Facteurs ajustés |
|---|---|---|---|
| Texte | — | 1 310 (1,9) | 1 310 (1,9) |
| Image + légende | 4 500 | 3 256 (4,0) | 936 (1,2) |
| Audio + légende | 270 | 4 051 (4,0) | 1 052 (2,0) |
| Vidéo + légende | 250 | 4 863 (5,0) | 471 (1,0) |
| Lidar | 216 | 2 412 (3,0) | 605 (1,0) |
| Contrôle | 1 100 | 1 171 (2,0) | 659 (1,0) |

**Un exemple par modalité.** La configuration du notebook (3,8 M) est entraînée sur une ligne réelle par modalité : 300 pas, lot de 1, taux maximal 8×10⁻³ avec décroissance cosinus, p ∈ (ε, 1], poids 1/p replié à 3. Un *facteur d'échelle* est le sous-échantillonnage du tokenizer, pas une échelle du codec. Aux facteurs ajustés seule la vidéo est mémorisée, le lidar presque (tableau 7). C'est surtout un effet de longueur : chaque facteur recadré au même nombre de jetons, toutes les exécutions mémorisent sauf l'audio au facteur 32 (figure `fig_overfit_heatmap.pdf` ; tableaux 12 à 14). Cette exception réapparaît sur un second recadrage (une graine). Le texte recadré à 300 jetons atteint 0,12.

Un facteur grossier est plus facile en partie parce qu'il retient moins : sur cet exemple audio, le signal sous-échantillonné a au plus 0,4 dB de rapport signal-sur-bruit, contre 3,4 à 29,8 dB pour le contrôle. Les entropies croisées ne sont donc pas comparables entre facteurs, et ces tests ne sélectionnent pas un facteur.

**Tableau 7 — À pleine longueur seule la vidéo est mémorisée (CE finale, moyenne de deux graines, départ ≈5,67 ; mémorisé : sous 0,5 nat ou 10 % du départ pour les deux corruptions).**

| Modalité | Facteur | Jetons de la modalité | Octet aléatoire | `<MASK>` | Mémorisé |
|---|---|---|---|---|---|
| Texte | — | 895 | 1,69 | 1,59 | non |
| Image | 2 | 786 | 2,16 | 2,12 | non |
| Audio | 32 | 503 | 2,07 | 1,28 | non |
| Contrôle | 8 | 514 | 1,69 | 1,26 | non |
| Lidar | 4 | 605 | 0,81 | 0,58 | presque |
| Vidéo | 4 | 320 | 0,06 | 0,28 | oui |

![À longueur égale presque tous les facteurs sont mémorisés](./fig_overfit_heatmap.png)

**Figure — À longueur égale (droite) presque tous les facteurs sont mémorisés, contrairement à pleine longueur (gauche). Une graine. Le pic du facteur vidéo 6 au pas 150 est une divergence transitoire.** *(Source : [`fig_overfit_heatmap.pdf`](./fig_overfit_heatmap.pdf))*

**Plus d'exemples.** La mémorisation ralentit quand le nombre de lignes par modalité augmente (figure `fig_memorization_scaling.pdf`, tableau 16). Seule, une ligne descend sous 0,14 ; deux lignes partageant une fenêtre apprennent plus lentement, et quatre fois les pas referment l'écart (tableau 8). Le nombre de lignes et celui des modalités ne sont pas encore séparés.

![Plus de lignes par modalité : mémorisation plus lente](./fig_memorization_scaling.png)

**Figure — Plus de lignes par modalité signifie une mémorisation plus lente à passes égales (une graine ; pointillés : $\ln 290$).** *(Source : [`fig_memorization_scaling.pdf`](./fig_memorization_scaling.pdf))*

**Tableau 8 — Le partage d'une fenêtre ralentit la mémorisation, et davantage de passes la rattrapent (environ 128 jetons par ligne, lot de 1).**

| Cas | Pas | Graines | CE d'entraînement : moyenne (étendue) |
|---|---|---|---|
| Texte seul | 300 | 3 | 0,003 (0,002–0,005) |
| Image seule (facteur 2) | 300 | 3 | 0,044 (0,007–0,076) |
| Audio seul (facteur 16) | 300 | 3 | 0,028 (0,005–0,062) |
| Audio seul (facteur 32) | 300 | 3 | 0,081 (0,003–0,135) |
| Deux lignes texte (texte) | 300 | 3 | 0,300 (0,163–0,560) |
| Texte + image (texte) | 300 | 3 | 0,393 (0,149–0,516) |
| Texte + image (image) | 300 | 3 | 0,068 (0,058–0,077) |
| Texte + image, passes ×4 (texte) | 1200 | 3 | 0,005 (0,001–0,013) |
| Texte + image, passes ×4 (image) | 1200 | 3 | 0,031 (0,001–0,064) |

### 5.5 Pilote d'entraînement multimodal

Le pilote prépare l'entraînement sur les jeux complets : la perte bouge-t-elle sur des lignes non vues, quel planning et quel budget doivent être utilisés pour l'exécution complète ? Un premier démarrage de 30 pas ne valide pas un taux d'apprentissage (tableau 15).

**Courbes d'apprentissage.** Après 400 pas sur 8 lignes par modalité, les lignes non vues restent près du niveau unigramme (tableau 9 ci-dessous). Seule l'image bat le plancher des fenêtres d'entraînement, et seulement de 0,09 nats face à un plancher ajusté sur 200 lignes. La vidéo passe sous le plancher uniquement sur les lignes d'entraînement, compatible avec la mémorisation.

**Tableau 9 — Pas de généralisation claire (« No clear generalization ») : CE au pas 400, moyenne (étendue) sur trois graines, face aux planchers unigramme.**

| Modalité | CE entraînement | CE non vues | Plancher | Plancher, 200 lignes |
|---|---|---|---|---|
| Toutes | 4,14 (4,12–4,17) | 4,30 (4,24–4,35) | — | — |
| Texte | 3,50 (3,46–3,52) | 3,48 (3,46–3,50) | 3,47 | 3,25 |
| Image | 5,35 (5,33–5,36) | 4,99 (4,72–5,13) | 5,41 | 5,08 |
| Vidéo | 4,83 (4,82–4,84) | 5,44 (5,43–5,47) | 5,33 | 5,30 |
| Audio | 4,51 (4,48–4,57) | 4,60 (4,53–4,68) | 4,40 | 4,43 |
| Lidar | 2,91 (2,90–2,93) | 2,99 (2,98–3,01) | 2,91 | 2,88 |
| Contrôle | 5,62 (5,60–5,63) | 5,64 (5,63–5,65) | 5,55 | 5,51 |

**Pilotes GPU.** Deux exécutions de 1 764 pas sur une RTX 5060 Ti (lot de 32, une graine chacune) comparent la diffusion pure au curriculum (figure `fig_pilots`). La diffusion pure finit plus bas en CE tenu à part (3,97 contre 4,19), principalement via l'image ; donc l'exécution complète n'utilise que de la diffusion (`configs/pretrain_full.yaml`). À environ 1,2 s par pas, une epoch (27 582 pas) prend environ neuf heures.

![Perte d'entraînement du pilote](./fig_pilot_train_loss.png)

![Évaluation du pilote](./fig_pilot_eval.png)

![CE tenue à part par modalité](./fig_pilot_modality_ce.png)

**Figure — Le curriculum n'apporte aucun bénéfice et coûte environ un nat sur l'image. Haut : perte d'entraînement et d'évaluation (dépendante de l'étape pour le curriculum). Bas : CE tenue à part par modalité.** *(Sources : [`fig_pilot_train_loss.pdf`](./fig_pilot_train_loss.pdf), [`fig_pilot_eval.pdf`](./fig_pilot_eval.pdf), [`fig_pilot_modality_ce.pdf`](./fig_pilot_modality_ce.pdf))*

**Facteurs d'échelle.** Dans une grille à longueur égale de 50 pas, chaque gain sur le plancher unigramme est négatif ; aucun facteur ne peut donc encore être choisi (tableau 17).

## 6. Discussion

**Dimensionnement calculatoire de la cible.** C'est un exercice de conception (Williams, Waterman & Patterson, 2009), pas une mesure. L'entraînement coûte $6N_{\text{act}}D=4{,}5\times10^{18}$ FLOPs pour $D=30$ Md de jetons (Kaplan et al., 2020), avec $D/N_{\text{act}}=1\,200$, bien en dessous de Pythia-14M (Biderman et al., 2023). Appliquer Chinchilla (Hoffmann et al., 2022) ou les lois d'échelle MoE (Ludziejewski et al., 2025 ; Abnar et al., 2025) à 25 M de paramètres actifs serait une extrapolation. Un micro-lot touche presque tous les experts ; le plus petit atteignant le point de crête $\mathcal{I}^{\ast}$ (bf16) vérifie :

Équation (3) — $T_{\min} = \dfrac{N_{\text{total}}}{N_{\text{act}}}\,\mathcal{I}^{\ast}$.

Avec les chiffres des fournisseurs (NVIDIA, 2018 ; NVIDIA, 2020 ; NVIDIA, 2022), cela donne $T_{\min}\approx$ 1,6 k–2,4 k jetons (T4, A100, H100) contre 200–300 pour un modèle dense : la sparsité n'est pas gratuite sur du matériel limité en mémoire. Seul le trafic de poids est compté (`scripts/experiments/roofline.py`).

**Vers un modèle fondationnel.** Aucun résultat ici ne soutient la généralisation. L'hypothèse est que le débruitage augmente les données par de nombreuses corruptions : les modèles de langage à diffusion peuvent mieux exploiter du texte répété que les autorégressifs (Prabhudesai et al., 2025 ; Ni et al., 2025), même si la cause peut être le masquage aléatoire lui-même (Gao et al., 2025). Ces résultats concernent du texte à plus grande échelle.

**Limitations.** Le bénéfice du codec sur un tokenizer ou sans codec n'est pas mesuré. Modèles minuscules ; mémorisation sur une phrase ou quelques lignes ; balayages à une seule exécution ; une graine pour les grilles d'échelles et les pilotes GPU ; métrique fondée sur le minimum d'une perte bruitée ; exécutions QKV et balayages précoces non reproductibles au bit ; aucun modèle baseline.

**Travaux futurs.** (i) Une exécution complète de pré-entraînement avec perte tenue à part par modalité face à des baselines triviaux ; (ii) une comparaison en bits par octet avec Pythia-14M (Biderman et al., 2023) et un modèle autorégressif sur les mêmes données, rapportant paramètres totaux, actifs et non-embedding ; (iii) des balayages semés et un contrôle du curriculum sur données diverses ; (iv) un débit mesuré en fonction de la taille du micro-lot pour tester l'équation (3) ; (v) l'exploration par étapes de `make explore`.

## 7. Conclusion

Lire des octets à plusieurs niveaux de zoom est praticable : Kairos optimise à très petite échelle et peut mémoriser des exemples courts de chaque modalité. La longueur d'exemple compte plus que le facteur d'échelle dans ces tests. Le pilote ne montre aucune généralisation claire, et le seul effet architectural marquant n'a pas été répliqué. L'étape suivante est une exécution complète de pré-entraînement avec baselines.

## Code et reproductibilité

Le code, les configurations et les logs sont dans le dépôt. Ablations : `kairos overfit configs/ablations/<nom>.yaml --steps 600 --mask-p-max 0.3 --no-mask-reweight --seed <n>`. Tests d'un exemple : `make overfit`, `make heatmaps`, `make overfit-report`. Pilote : `scripts/experiments/` (`run_lr_seeds.sh`, `run_curve_seeds.sh`, `modality_scale_grid.py`, `memorization_scaling.py`, `memorization_isolation.py`) ; plans dans `pilot_plans.py` ; voir `docs/TRAINING.md`. Résultats dans `docs/experiments/results/`.

---

## Appendice A — Algorithmes

Codec (algorithme 2), agrégation résiduelle (algorithme 3), gate mémoire (algorithme 4) et pas d'entraînement (algorithme 5).

**Algorithme 2 — PyramidalCodec, mode « conv » : encoder, backbone par échelle, décoder.** Entrée : $x\in\mathbb{R}^{B\times L\times d}$ ; tailles de patchs $p_1,\ldots,p_S$ ; backbones $f_1,\ldots,f_S$.
1. $h \leftarrow \mathrm{Mixer}_{\mathrm{pre}}(x)$ *(mélange de canaux partagé, calculé une fois)*
2. Pour $s=1$ à $S$ :
   - $h_s \leftarrow \mathrm{GroupedConv1d}(\mathrm{PadToMultiple}(h, p_s);\ \mathrm{kernel}=\mathrm{stride}=p_s)$
   - $z_s \leftarrow \mathrm{Mixer}_s(h_s)$ *($\lceil L/p_s\rceil$ positions)*
   - $\tilde z_s \leftarrow f_s(z_s)$ *(positions actives seules, choisies par le routeur d'échelles)*
   - $u_s \leftarrow \mathrm{Trim}_L(\mathrm{Mixer}'_s(\mathrm{ConvTranspose1d}(\tilde z_s)))$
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

**Flow matching** (non pondéré, marche linéaire ou cubique) n'est pas séparé du contrôle pondéré par 1/p sur données mémorisées : différences appariées de −0,008 ± 0,065 et +0,005 ± 0,085 à 10⁻³, −0,009 ± 0,072 et −0,048 ± 0,091 à 8×10⁻³. Sur 24 passages tenus à part (48 d'entraînement, 1 000 pas), les deux bras sont moins bons sur toutes les graines : +0,032 ± 0,009 et +0,077 ± 0,010, puis +0,084 ± 0,019 et +0,214 ± 0,123. À 8×10⁻³ leur CE d'entraînement sur cette tâche est plus basse (−0,086 ± 0,057 ; −0,161 ± 0,144), et toutes les valeurs tenues à part dépassent une référence unigramme indicative (3,446 nats). L'échantillonneur à borne d'entropie bat l'échantillonneur d'Euler du flow matching à 10⁻³ ; les deux saturent à 8×10⁻³. La cause n'est pas isolée.

**Tableau 10 (annexe B) — Le flow matching n'apporte aucun gain et élargit l'écart tenu à part (moyenne ± écart-type, quatre graines ; `docs/experiments/ablations_codec_attention.md`, §11).**

| Bras | Sous-ensemble mémorisé : 10⁻³ | Sous-ensemble mémorisé : 8×10⁻³ | Passages tenus à part : 10⁻³ | Passages tenus à part : 8×10⁻³ |
|---|---|---|---|---|
| Pondéré 1/p (contrôle) | 0,140 ± 0,099 | 0,082 ± 0,106 | 3,494 ± 0,026 | 3,591 ± 0,045 |
| Flow matching, marche linéaire | 0,132 ± 0,137 | 0,073 ± 0,052 | 3,526 ± 0,025 | 3,675 ± 0,064 |
| Flow matching, marche cubique | 0,145 ± 0,078 | 0,034 ± 0,027 | 3,571 ± 0,030 | 3,805 ± 0,079 |

**Optimiseur et échantillonnage de bruit.** À 8×10⁻³, retenu pour les trois optimiseurs par un balayage à deux graines, aucun bras n'est séparé d'AdamW.

**Tableau 11 (annexe B) — Chaque différence appariée est plus petite que son écart-type (1 800 pas ; `docs/experiments/training_algorithms.md`).**

| Bras | Graines | CE de référence (moyenne ± écart-type) | Différence appariée à AdamW |
|---|---|---|---|
| AdamW | 4 | 0,082 ± 0,106 | — |
| AdamW (betas 0,9/0,95, decay 0,1, warmup) | 4 | 0,052 ± 0,065 | −0,030 ± 0,105 (inférieur sur 3/4) |
| Muon sur les matrices du backbone | 4 | 0,052 ± 0,050 | −0,030 ± 0,061 (inférieur sur 3/4) |
| t stratifié | 4 | 0,069 ± 0,045 | −0,013 ± 0,112 (inférieur sur 2/4) |
| t antithétique | 4 | 0,136 ± 0,124 | +0,054 ± 0,159 (inférieur sur 2/4) |

## Appendice C — Résultats détaillés

**Tableau 12 (annexe C) — Un exemple par facteur d'échelle à pleine longueur (octets aléatoires, une graine, 300 pas) ; gras : mémorisé. La longueur croît quand le facteur se raffine.**

| Modalité | Facteur : CE finale | | | | | |
|---|---|---|---|---|---|---|
| Image | 1 : 4,26 | 2 : 2,05 | 3 : 1,10 | **4 : 0,02** | **6 : 0,01** | |
| Vidéo | 2 : 2,66 | **3 : 0,50** | **4 : 0,03** | **6 : 0,01** | **8 : 0,01** | |
| Lidar | 1 : 1,74 | 2 : 1,79 | 4 : 0,71 | **8 : 0,07** | | |
| Audio | 8 : 3,83 | 16 : 2,97 | 32 : 1,94 | **64 : 0,03** | | |
| Contrôle | 2 : 4,06 | 4 : 3,05 | 8 : 1,52 | 16 : 1,61 | **32 : 0,09** | **64 : 0,01** |

**Tableau 13 (annexe C) — Même chose, recadrée à longueur égale : seul l'audio au facteur 32 échoue.** *(Sans étiquette LaTeX dans le source ; numérotation donnée ici.)*

| Modalité | Jetons | Facteur : CE finale (longueur égale) | | | | | |
|---|---|---|---|---|---|---|---|
| Image | 116 | 1 : 0,01 | 2 : 0,01 | 3 : 0,01 | 4 : 0,05 | 6 : 0,01 | |
| Vidéo | 64–95 | 2 : 0,01 | 3 : 0,01 | 4 : 0,01 | 6 : 0,01 | 8 : 0,01 | |
| Lidar | 308–316 | 1 : 0,02 | 2 : 0,05 | 4 : 0,33 | 8 : 0,07 | | |
| Audio | 253–257 | 8 : 0,56 | 16 : 0,30 | **32 : 2,25** | 64 : 0,04 | | |
| Contrôle | 66–70 | 2 : 0,01 | 4 : 0,02 | 8 : 0,01 | 16 : 0,01 | 32 : 0,02 | 64 : 0,01 |

**Tableau 14 (annexe C) — Pas jusqu'à la moitié / au dixième de la CE initiale à longueur égale (résolution de 30 pas ; « -- » : non atteint).** *(Contenu du fichier `tables/overfit_speed.tex`.)*

| Modalité | Facteur : pas jusqu'à 1/2 / pas jusqu'à 1/10 de la CE de départ (longueur égale) | | | | | |
|---|---|---|---|---|---|---|
| Image | 1 : 60/120 | 2 : 60/90 | 3 : 30/90 | 4 : 60/120 | 6 : 60/90 | |
| Vidéo | 2 : 60/60 | 3 : 60/90 | 4 : 60/90 | 6 : 30/60 | 8 : 60/90 | |
| Lidar | 1 : 30/150 | 2 : 30/150 | 4 : 30/180 | 8 : 30/210 | | |
| Audio | 8 : 60/270 | 16 : 60/150 | 32 : 60/-- | 64 : 60/90 | | |
| Contrôle | 2 : 60/60 | 4 : 60/90 | 8 : 60/60 | 16 : 60/60 | 32 : 60/90 | 64 : 60/60 |

**Tableau 15 (annexe C) — Démarrage bref sur lignes réelles (33 pas, deux graines) : CE tenue à part, moyenne (écart entre graines), et CE d'entraînement.** *(Aussi cité en §5.5.)*

| Taux d'apprentissage | CE tenue à part : moyenne (écart) | texte | image | vidéo | audio | lidar | contrôle |
|---|---|---|---|---|---|---|---|
| 0,001 | 5,17 (0,05) | 4,87 | 5,54 | 5,49 | 5,25 | 4,97 | 5,74 |
| 0,003 | 4,72 (0,02) | 4,14 | 5,51 | 5,39 | 4,91 | 4,33 | 6,00 |
| 0,008 | 4,49 (0,05) | 3,80 | 5,58 | 5,39 | 4,69 | 3,49 | 6,28 |

**Tableau 16 (annexe C) — CE d'entraînement après environ 300 passes, par lignes par modalité.** *(Aussi cité en §5.4.)*

| Lignes | Fenêtres | Toutes | Texte | Image | Vidéo | Audio |
|---|---|---|---|---|---|---|
| 1 | 2 | 0,61 | 0,58 | 1,13 | 0,12 | 1,31 |
| 2 | 3 | 1,63 | 1,54 | 1,97 | 0,74 | 2,52 |
| 4 | 5 | 2,87 | 2,59 | 3,78 | 1,87 | 3,63 |
| 8 | 11 | 3,80 | 3,52 | 5,13 | 3,99 | 4,53 |

**Tableau 17 (annexe C) — Tous les gains sont négatifs après 50 pas (longueur égale, une graine ; plancher ajusté sur les jetons d'entraînement ou sur au plus 200 autres lignes).** *(Aussi cité en §5.5.)*

| Modalité | Facteur | Jetons/ligne | CE pas 50 : entraînement | CE pas 50 : non vues | Plancher : entraînement | Plancher : 200 lignes | Gain : entraînement | Gain : 200 lignes |
|---|---|---|---|---|---|---|---|---|
| Image | 1 | 116 | 4,86 | 6,17 | 5,68 | 5,48 | −0,49 | −0,69 |
| Image | 2 | 116 | 4,84 | 5,87 | 5,53 | 5,46 | −0,34 | −0,41 |
| Image | 3 | 116 | 4,76 | 6,01 | 5,54 | 5,47 | −0,47 | −0,54 |
| Image | 4 | 116 | 4,73 | 6,09 | 5,55 | 5,41 | −0,54 | −0,68 |
| Image | 6 | 116 | 5,11 | 6,34 | 5,63 | 5,41 | −0,72 | −0,93 |
| Vidéo | 2 | 62 | 3,98 | 6,16 | 5,00 | 4,74 | −1,17 | −1,42 |
| Vidéo | 3 | 62 | 4,20 | 6,19 | 5,11 | 4,83 | −1,08 | −1,36 |
| Vidéo | 4 | 62 | 4,39 | 6,19 | 5,27 | 5,10 | −0,92 | −1,09 |
| Vidéo | 6 | 62 | 4,31 | 6,13 | 5,29 | 5,20 | −0,84 | −0,93 |
| Vidéo | 8 | 62 | 4,41 | 6,40 | 5,28 | 5,18 | −1,12 | −1,22 |
| Lidar | 1 | 308 | 2,46 | 2,72 | 2,71 | 2,65 | −0,01 | −0,07 |
| Lidar | 2 | 316 | 2,53 | 2,83 | 2,76 | 2,69 | −0,07 | −0,13 |
| Lidar | 4 | 316 | 2,66 | 2,91 | 2,86 | 2,80 | −0,05 | −0,11 |
| Lidar | 8 | 308 | 2,77 | 3,01 | 2,98 | 2,92 | −0,03 | −0,09 |
| Audio | 8 | 257 | 4,29 | 5,02 | 4,88 | 4,74 | −0,14 | −0,28 |
| Audio | 16 | 257 | 4,10 | 4,75 | 4,69 | 4,59 | −0,06 | −0,16 |
| Audio | 32 | 255 | 3,96 | 4,62 | 4,48 | 4,41 | −0,14 | −0,22 |
| Audio | 64 | 253 | 3,87 | 4,45 | 4,38 | 4,30 | −0,07 | −0,15 |
| Contrôle | 2 | 70 | 4,83 | 6,38 | 5,74 | 5,54 | −0,65 | −0,85 |
| Contrôle | 4 | 70 | 4,74 | 6,48 | 5,72 | 5,52 | −0,76 | −0,96 |
| Contrôle | 8 | 70 | 4,75 | 6,45 | 5,71 | 5,52 | −0,74 | −0,93 |
| Contrôle | 16 | 70 | 4,85 | 6,18 | 5,66 | 5,51 | −0,52 | −0,67 |
| Contrôle | 32 | 70 | 4,94 | 6,16 | 5,63 | 5,52 | −0,53 | −0,64 |
| Contrôle | 64 | 66 | 4,92 | 6,38 | 5,70 | 5,49 | −0,69 | −0,89 |

---

*Fin de la traduction. Source : [`kairos_paper.tex`](./kairos_paper.tex).*
