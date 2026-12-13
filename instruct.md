# Instruct

## Workflow Initial
1. Lister les fichiers du projet
2. Extraire le ZIP livrable dans git et ajouter `outbox_kairos.zip` au `.gitignore`
3. Détecter le profil : afficher `[profil: sandbox]` ou `[profil: pc-local]` (indications : nvidia-smi, torch.cuda.is_available(), df -h sur disque projet)
4. Produire une analyse extrêmement brève

À chaque compaction automatique, relire ce fichier `instruct.md`.

## Contexte
- Objectif fourni dans `FOCUS='...'`. Sans FOCUS, demander avant toute action non triviale.

## Profils
**Profil A — sandbox limitée :**
- CPU-only strict (`setup_limited_sandbox_torch.sh`) → installer torch CPU : `bash scripts/setup_limited_sandbox_torch.sh && source ~/torch_env.sh`
- Disque réduit/éphémère → scratch dans `/tmp/opencode`
- Processus éphémères → foreground + lots `timeout 270 -m "not integration"`

**Profil B — pc-local :**
- GPU éventuel selon CUDA ou ROCM détectée (`uv sync`) → installer avec extras : `uv sync --group default` ou extras CUDA/ROCM selon besoin matériel détecté
- Disques pleins, arrière-plan persistant possible
- Pas de timeout forcé sauf run volontairement lent

## Règles communes
- Analyses brèves + documentées ; corrélation ≠ causalité
- Tout changement accompagné d'un test validé
- Sur A cibler concernés plutôt que suite complète (cœur unique → lots)
- Ruff strict (`ruff check`, `ruff format --check`)
- Commentaires max une ligne isolée par logique changeuse, jamais consécutives
- Pas de docstrings multilignes ; résumé ≤100 caractères quand requis par outil/CI
- Appliquer d'abord aux fichiers touchés (refactor global non requis sauf demande explicite)
- Code à la volée utile au projet → consolidé dans le repo (emplacement adapté + test), pas laissé jetable

## Livrables obligatoires (chaque réponse)
Un ZIP mis à jour du projet contenant code + configs :
- Inclure : kairos/, tests/, scripts/, configs/, docs/, notebook/, Makefile, pyproject.toml, uv.lock, LICENSE, .gitignore, README.md.
- Exclusions explicites : checkpoints/, datasets (*.jsonl/*.zim/*.bz2), caches (.ruff_cache/.pytest_cache), archives/, unused/, dist/, project_structure.json.
- Cible par défaut `/home/fabienfrfr/Documents/dev/Kairos/outbox_kairos.zip` (modif uniquement via montage externe dédié ou contrainte signalée dans FOCUS).

## Confirmation post-session
Après chaque lot important, rappeler profil utilisé + divergence notable vis-à-vis attentes habituelles (ex.: GPU absent malgré hardware présent).