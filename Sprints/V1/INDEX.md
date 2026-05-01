# Modelfit V2 — Sprints `modelfit run`
> Commande adaptative de sélection de modèle
> Chaque sprint est autonome, testable, mergeable indépendamment.

## Ordre d'exécution

| Sprint | Fichier | Scope | Tests ajoutés |
|--------|---------|-------|---------------|
| S01 | [S01-meets-target.md](S01-meets-target.md) | `profiles.py` — critère d'arrêt | ~8 |
| S02 | [S02-is-installed-locally.md](S02-is-installed-locally.md) | `installer.py` — check local | ~6 |
| S03 | [S03-catalog-run-mode.md](S03-catalog-run-mode.md) | `models_catalog.py` — tri + cap | ~6 |
| S04 | [S04-cmd-run.md](S04-cmd-run.md) | `cli.py` — orchestration boucle | ~10 |
| S05 | [S05-tests-integration.md](S05-tests-integration.md) | Tests end-to-end `cmd_run` | ~8 |

## Dépendances

```
S01 ──► S04
S02 ──► S04
S03 ──► S04
S04 ──► S05
```

S01, S02, S03 peuvent être faits en parallèle.
S04 dépend des trois. S05 dépend de S04.

## Invariants à respecter dans tous les sprints

- stdlib uniquement (zero dep externe)
- Aucun test existant ne doit casser (195 passed)
- `confirm_pull=True` par défaut dans installer.py — jamais contournable sauf `--auto-pull`
- Aucune écriture hors `~/.modelfit/` et `results/local/`
- `_gpu_snap()` retourne toujours 4 valeurs dans les mocks

## Cible fonctionnelle

```
modelfit run
  → détecte machine
  → fetch catalogue filtré (VRAM croissante)
  → pour chaque candidat : pull → quick bench → score
  → s'arrête dès que score >= TARGET_THRESHOLD
  → rapport final
```
