# Sprint S04 — `cmd_run()` dans `cli.py`

## Objectif

Implémenter la commande `modelfit run` : l'assistant de sélection adaptatif.
Orchestre tout l'existant dans une boucle intelligente.

**Dépendances** : S01 + S02 + S03 doivent être terminés.

---

## Fichier modifié

`cli.py`

---

## Ce qui ne change pas

- `cmd_novice()`, `cmd_expert()`, `cmd_single()`, `cmd_report()`, `cmd_contribute()`
- `runner.py`, `profiles.py` (hors S01), `installer.py` (hors S02)
- `models_catalog.py` (hors S03)

---

## Arguments de la commande

```
python cli.py run [--target fast|balanced|quality] [--auto-pull] [--dry-run] [--full-bench]
```

| Argument | Défaut | Description |
|----------|--------|-------------|
| `--target` | `balanced` | Critère d'arrêt : fast / balanced / quality |
| `--auto-pull` | False | Pull sans confirmation (non-interactif) |
| `--dry-run` | False | Détecte + affiche le plan, aucune inférence |
| `--full-bench` | False | Lance un bench complet sur le finaliste (3 runs, PRESET_CODING) |

---

## Implémentation

### Structure générale

```python
def cmd_run(args):
    """
    RUN mode: adaptive model selection.

    Phases:
      1. Detect hardware + Ollama
      2. Fetch catalogue (mode="run", sorted by VRAM ascending)
      3. Loop: for each candidate
           a. pull (with confirmation unless --auto-pull)
           b. quick bench (PRESET_QUICK, 1 run)
           c. score → if meets_target(args.target) → STOP
      4. Optional full bench on winner (--full-bench)
      5. Save + report
    """
```

### Phase 1 — Environnement (identique à cmd_novice)

```python
profile = hw_detect()
print(f"  Hardware : {hw_summary(profile)}")
ck = ollama_check()
print(f"  Ollama   : {ck_summary(ck)}")
_check_ollama_or_exit(fix_instructions, ck)
```

### Phase 2 — Catalogue

```python
catalog = catalog_fetch(profile=profile, mode="run", verbose=True)
if not catalog.models:
    print("  No compatible models found.")
    sys.exit(1)

candidates = catalog.models  # déjà triés VRAM croissante (S03)

print(f"\n  {len(candidates)} candidates (sorted lightest → heaviest):")
for i, m in enumerate(candidates, 1):
    tier_tag = "GPU" if m.fits_gpu else "CPU"
    print(f"  [{i:>2}] [{tier_tag}] {m.name:<42} ~{m.estimated_vram_mb:>5} MB")

if args.dry_run:
    print("\n  [DRY RUN] Plan shown. No inference will run.")
    return
```

### Phase 3 — Boucle adaptative (cœur de la commande)

```python
winner = None
all_results: list[dict] = []   # accumule les scores pour le rapport final

for m in candidates:
    _sep("-")
    print(f"\n  Testing : {m.name}")

    # 3a. Pull si nécessaire
    if not is_installed_locally(m.name):
        if args.auto_pull:
            print(f"  Pulling {m.name}...")
            pull(m.name, ask_confirmation=False)
        else:
            answer = input(f"  {m.name} is not installed. Pull it? [Y/n] ").strip().lower()
            if answer in ("n", "no"):
                print("  Skipped.")
                continue
            pull(m.name, ask_confirmation=False)   # déjà confirmé ci-dessus

    # 3b. Quick bench (1 run, PRESET_QUICK)
    print(f"  Running quick benchmark (3 prompts x 1 run)...")
    config = RunnerConfig(
        models   = [m.name],
        prompts  = get_preset("quick"),
        num_runs = 1,
        save_dir = RESULTS_LOCAL,
    )
    session = bench_run(config)

    # 3c. Score + décision
    result = rec_score(session, profile=profile)
    best = result.best_model()

    if best is None or best.tok_s_avg <= 0:
        print(f"  → No valid result (crash or OOM). Skipping.")
        continue

    print(f"  → {best.tok_s_avg:.1f} tok/s | score {best.score_final:.2f} | [{best.speed_label}]")
    all_results.append(result.to_dict())

    if result.meets_target(args.target):
        print(f"\n  ✓ Target '{args.target}' met ! Stopping search.")
        winner = best
        break
    else:
        thresholds = TARGET_THRESHOLDS[args.target]
        print(
            f"  ✗ Below target ({thresholds['min_tok_s']} tok/s "
            f"/ score {thresholds['min_score']:.2f}). Trying next..."
        )

# Si aucun modèle ne passe le seuil → prendre le meilleur quand même
if winner is None and all_results:
    print(f"\n  [WARNING] No model met the '{args.target}' target.")
    print(f"  Recommending best available:")
    # Trier all_results par score_final desc et prendre le premier
    best_result = max(
        all_results,
        key=lambda r: r["scored_models"][0]["score_final"] if r["scored_models"] else 0,
    )
    winner_dict = best_result["scored_models"][0] if best_result["scored_models"] else None
    if winner_dict:
        print(f"  → {winner_dict['model']} ({winner_dict['tok_s_avg']:.1f} tok/s)")
```

### Phase 4 — Full bench optionnel

```python
if winner and args.full_bench:
    print(f"\n  Running full benchmark on {winner.model}...")
    print(f"  (PRESET_CODING, 3 runs — takes ~15-30 min)")
    config_full = RunnerConfig(
        models   = [winner.model],
        prompts  = get_preset("coding"),
        num_runs = 3,
        save_dir = RESULTS_LOCAL,
    )
    session_full = bench_run(config_full)
    result_full  = rec_score(session_full, profile=profile)
    print()
    _header("FULL BENCH RESULTS")
    print(result_full.summary())
    _save_result(session_full.to_dict(), profile.to_dict(), result_full.to_dict()["recommendations"])
```

### Phase 5 — Rapport final

```python
_sep()
_header("RECOMMENDATION")
if winner:
    print(f"  Model   : {winner.model}")
    print(f"  Speed   : {winner.tok_s_avg:.1f} tok/s [{winner.speed_label}]")
    print(f"  Score   : {winner.score_final:.2f} / 1.00")
    print(f"  VRAM    : {winner.vram_avg_mb:.0f} MB")
    print(f"\n  Run 'python cli.py report --last' for full details.")
else:
    print("  No compatible model found for your hardware.")
    print("  Try: python cli.py run --target quality")
```

---

## Ajout au parser

Dans `build_parser()`, ajouter après le bloc `single` :

```python
# run
p_run = sub.add_parser("run", help="Adaptive model selection (recommended)")
p_run.add_argument(
    "--target", default="balanced",
    choices=["fast", "balanced", "quality"],
    help="Selection target: fast (>8 tok/s) | balanced (>3 tok/s) | quality (>1.5 tok/s)",
)
p_run.add_argument(
    "--auto-pull", action="store_true", default=False,
    help="Pull models without confirmation prompt",
)
p_run.add_argument(
    "--dry-run", action="store_true", default=False,
    help="Show plan without running inference",
)
p_run.add_argument(
    "--full-bench", action="store_true", default=False,
    help="Run full PRESET_CODING benchmark on the winner",
)
```

Et dans `dispatch` :

```python
"run": cmd_run,
```

---

## Imports lazy à ajouter dans `_import_recommender()`

```python
def _import_recommender():
    from recommender.profiles import score as rec_score, TARGET_THRESHOLDS
    from recommender.installer import install_recommended, is_installed_locally, pull
    return rec_score, install_recommended, TARGET_THRESHOLDS, is_installed_locally, pull
```

---

## Critères de done

- [ ] `cmd_run()` implémentée dans `cli.py`
- [ ] Parser `run` avec 4 arguments ajouté dans `build_parser()`
- [ ] `dispatch["run"] = cmd_run` ajouté
- [ ] `_import_recommender()` mis à jour pour exporter `TARGET_THRESHOLDS`, `is_installed_locally`, `pull`
- [ ] `pytest` global : 0 régression (195+ passed)
- [ ] Test manuel : `python cli.py run --dry-run` affiche le plan sans inférence
- [ ] Test manuel : `python cli.py run --target fast --auto-pull` boucle correctement

---

## Note sur la gestion d'erreur

- OOM / crash d'un modèle : déjà géré par `runner.py` (skip + `done_reason=""`)
- Le `best_model()` retourne `None` si `scored_models=[]` → le `if best is None` le capte
- `KeyboardInterrupt` : géré dans `main()` existant (`try/except KeyboardInterrupt`)
- Si `pull()` échoue (réseau, pas d'espace) : `pull()` doit retourner False / logger l'erreur
  → vérifier dans `installer.py` que c'est le cas (sinon : S02 bis)
