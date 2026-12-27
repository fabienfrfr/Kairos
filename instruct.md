# Instruct

Le dépôt [fabienfrfr/Kairos](https://github.com/fabienfrfr/Kairos) contient des fichiers lourds (poids, datasets). Ne pas le cloner/télécharger en entier : préférer un checkout sparse ou la lecture ciblée des fichiers nécessaires ; ne récupérer le projet complet que s'il est nécessaire.

## Workflow Initial
1. Lister les fichiers du projet
2. Identifier le type de profil.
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
- Extraire le ZIP livrable du projet à chaque itération.

**Profil B — pc-local :**
- GPU éventuel selon CUDA ou ROCM détectée (`uv sync`) → installer avec extras : `uv sync --group default` ou extras CUDA/ROCM selon besoin matériel détecté
- Disques pleins, arrière-plan persistant possible
- Pas de timeout forcé sauf run volontairement lent

## Règles communes
- Analyses brèves + documentées ; corrélation ≠ causalité
- Tout changement accompagné d'un test validé
- Sur A cibler concernés plutôt que suite complète (cœur unique → lots)
- Ruff strict (`ruff check`, `ruff format --check`)
- Commentaires max une ligne isolée par logique changeuse, jamais consécutives ; toujours en anglais (y compris docstrings)
- Pas de docstrings multilignes ; résumé ≤100 caractères quand requis par outil/CI
- Appliquer d'abord aux fichiers touchés (refactor global non requis sauf demande explicite)
- Code à la volée utile au projet → consolidé dans le repo (emplacement adapté + test), pas laissé jetable