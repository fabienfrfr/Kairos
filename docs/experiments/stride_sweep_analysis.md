# Stride sweep — analyse des premiers résultats

**Statut : grille partielle.** Seuls `image_caption`, P=3, seeds 0–1 sont présents. La grille complète (5 modalités × {3,5,9,16,25} × seeds 0–4) reste à lancer ; cette note sert de contrôle qualité sur le harnais et de point de comparaison pour la suite.

## Protocole (rappel)

Item 1 de `planned_experiments.md` : test d'overfit en patch size unique (`num_scales: 1`, `model.stride = P`). Protocole §12 (`ablations_codec_attention.md`) : une vraie ligne par modalité répétée 16 fois (batch 4 → 4 steps optimizer/époque), puis la ligne suivante unseen pour un CE de référence ; 600 steps, mask p_max 0.3, pas de reweight, lr 1e-3, seeds 0–4. CPU-only sur `pc-local` (~5 min/run à 4 threads ; ~12 h la grille en séquentiel, quelques heures en parallèle par modalité).

## Résultats observés (à ce jour)

| Run | Steps | CE train init → min | CE heldout init → min → final | Floor unigram (IMAGE) | Durée |
| --- | --- | --- | --- | --- | --- |
| `image_caption_p3_seed0` | 40 (smoke test court, volontairement tronqué) | 5.68 → 5.18 | 5.67 → 5.53 → 5.53 | 5.73 | 20 s |
| `image_caption_p3_seed1` | 600 (complet) | 5.67 → **4.07** (min à step 580, encore descendant) | 5.67 → 5.50 (step 80) → 6.43 | 5.73 | 299 s |

## Premières observations

- Le harnais fonctionne de bout en bout sur CPU : correction du fallback noyau delta-rule (`kairos/attentions.py`) et surcharge du régime de mask (`learning_curves.py`, rétrocompatible), avec tests.
- À 600 steps, la modalité image **n'a pas atteint la mémorisation** (CE train encore à 4.07, loin du < 1.0 des textes en §12) et le gain net sur le floor unigram est modeste (~1.6 nats). Le CE de heldout ne creuse pas non plus : pas de surapprentissage franche encore — modèle en phase d'apprentissage précoce pour cette modalité, ce qui peut signaler un lr ou un budget insuffisants *pour l'image*.
- Conséquence pour la comparaison de strides : à ce stade on mesure surtout « combien de steps jusqu'à un CE bas », pas seulement une valeur finale ; métriques à surveiller : min CE train, steps-to-≤1.0 (si atteint), CE heldout min/final, écart au floor unigram.

## Suite

1. Lancer la grille complète en parallèle (un process par modalité).
2. Comparer P ∈ {3,…,25} : courbes CE par step, steps-to-≤1.0, spread entre seeds ; décider si le protocole §12 (600 steps, lr 1e-3) doit être adapté à l'image (plus de steps/lr plus élevé).
3. Mettre cette page à jour avec le tableau complet + données par step (réferences de courbes depuis les JSON).

Les résultats bruts (log pas-à-pas, CE par modalité, config de chaque run) sont dans `docs/experiments/results/stride_sweep/<mod>_p<P>_seed<S>.json`. Relancer/reprendre : `python scripts/experiments/run_stride_sweep.py --modality image_caption` (reprise automatique des runs terminés ; checkpoint dans `/tmp/opencode/stride_sweep/`).