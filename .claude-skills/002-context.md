# MODELFIT -- TECH + PROJECT CONTEXT (mis a jour 2026-04-26)

## ENVIRONNEMENT
- Python 3.11+ | D:\Vibe\modelfit\
- OS Windows 11 (dev principal) | Linux + macOS supportes (best-effort)
- Ollama requis, installe localement
- Pas de Docker, pas d API cloud

## STACK DEPENDANCES
- stdlib uniquement pour le coeur (detect/ + recommender/)
- pytest >= 7.0 (tests uniquement)
- psutil (optionnel, RAM monitoring)
- rich (optionnel, UI terminal)
- requests non utilise : urllib.request stdlib partout

## MATERIEL DE REFERENCE (profil seed #001)
- GPU : Nvidia Quadro M2000M | VRAM : 4 GB GDDR5 | CUDA 12.1 / Compute 5.0
- RAM : 24 GB | CPU : Intel Xeon E3-1505M v5 (8 cores)
- OS : Windows 11 | Ollama : 0.21.2
- Tier detecte : GPU_MID

## RESULTATS BENCHMARK (profil #001 -- etat 2026-04-26)

### Tier GPU (full-CUDA, journee)
| Modele | tok/s | VRAM MB | Verdict |
|---|---|---|---|
| gemma4:e2b | 38.4 (GPU) | 1580 | FAST -- champion Tier 1 |
| qwen3:4b | 8.16 | 2865 | FAST fallback |
| gemma3:4b | 6.76 | 3300 | Stable reference |
| phi4-mini-reasoning | 5.67 | 3100 | Reasoning |
| gemma4:e4b | 5.21 | 3800 | Borderline VRAM |
| phi4-mini | SKIP | -- | OOM systematique sur 4 GB |

### Tier CPU/Hybride (overnight)
| Modele | tok/s | RAM MB | Verdict |
|---|---|---|---|
| qwen3:30b-a3b | 5.31 | 18000 | MoE surprise -- 3B actifs/tok |
| qwen3:8b | 3.79 | 5200 | Quality 8B |
| deepseek-r1:8b | 3.68 | 5200 | Quality reasoning |
| qwen3:14b | 1.79 | 9300 | Overnight only |
| deepseek-r1:14b | 1.66 | 9000 | Overnight only |

### Recommandations profil #001
- FAST : gemma4:e2b (38.4 tok/s GPU)
- QUALITY : qwen3:30b-a3b (5.31 tok/s MoE)
- CODING : gemma4:e2b (meilleur score code+debug)

## ARBORESCENCE (D:\Vibe\modelfit)

```
modelfit/
|-- cli.py                   Point d entree (5 commandes)
|-- reporter.py              JSON + HTML self-contained
|-- LICENSE                  MIT
|-- README.md
|-- requirements.txt         pytest>=7.0 (rich optionnel)
|-- .gitignore
|-- run.ps1                  Launcher Windows
|-- run.sh                   Launcher Linux/macOS
|
|-- detect/
|   |-- __init__.py
|   |-- hardware.py          GPU/VRAM/RAM/CPU/OS detection (280 lignes)
|   |   Classes : GpuInfo, HardwareProfile
|   |   Fonctions : detect(), summary()
|   |   Tiers : GPU_HIGH/MID/LOW | CPU_HIGH/MID/LOW
|   |-- ollama_check.py      Version Ollama, CUDA, env vars (260 lignes)
|   |   Classes : OllamaCheck, EnvIssue
|   |   Fonctions : check(), summary(), fix_instructions()
|   |   Detecte : OLLAMA_NUM_GPU=0, CUDA_VISIBLE_DEVICES=NoDevFiles
|   |-- models_catalog.py    fetch ollama.com/library + cache 24h (320 lignes)
|       Classes : ModelCandidate, CatalogResult
|       Fonctions : fetch(), filter_for_hardware(), summary()
|       Cache : ~/.modelfit/catalog_cache.json
|
|-- benchmark/
|   |-- __init__.py
|   |-- prompts.py           18 prompts, 6 categories (200 lignes)
|   |   Classes : Prompt
|   |   Presets : PRESET_QUICK (3), PRESET_CODING (6), PRESET_FULL (18)
|   |   Fonctions : get_prompt(), get_by_category(), get_preset()
|   |-- runner.py            Moteur execution V2 (530 lignes)
|       Classes : RunResult, ModelResult, BenchmarkSession, RunnerConfig
|       Fonctions : run(), quick_rank()
|       V2 : adaptive timeouts, token multipliers, response saving,
|            GPU temp safety, RAM threshold, dry_run mode
|       _gpu_snap() -> (vram_used, vram_total, gpu_util, temp_c)  # 4 valeurs
|
|-- recommender/
|   |-- __init__.py
|   |-- profiles.py          Scoring + recommandations (300 lignes)
|   |   Classes : ScoredModel, Recommendation, ProfileResult
|   |   Fonctions : score()
|   |   Poids : FAST 60% speed + 20% TTFT + 20% stabilite
|   |-- installer.py         ollama pull avec confirmation (220 lignes)
|       Fonctions : pull(), pull_many(), install_recommended(), confirm_pull()
|       Invariant : ask_confirmation=True par defaut, jamais contournable
|
|-- results/
|   |-- community/           Profils contributeurs (versiones git)
|   |   |-- quadro-m2000m-24gb-win11-001.json   Profil seed #001
|   |-- local/               Resultats locaux (gitignore)
|
|-- tests/
|   |-- __init__.py
|   |-- test_detect.py       48 tests -- hardware + ollama + catalog
|   |-- test_benchmark.py    82 tests -- prompts + runner V2
|   |-- test_recommender.py  46 tests -- profiles + installer
|   |-- test_cli.py          30 tests -- parser + helpers + commands
|   |-- test_reporter.py     23 tests -- JSON + HTML
```

## ETAT DES TESTS (2026-04-29 -- apres sprints V2)
- **195 passes** (valides) + **~37 nouveaux** (ecrits, non encore valides par pytest)
- test_detect.py    : 48 + 6 nouveaux (TestCatalogRunMode)
- test_benchmark.py : 89 (stable)
- test_recommender.py : 46 + 17 nouveaux (TestBestModel x2, TestMeetsTarget x9, TestIsInstalledLocally x6)
- test_cli.py       : 30 + 8 nouveaux (TestCmdRun)
- test_reporter.py  : 23 (stable)
- Cible apres validation : **232 passed**

## TIMEOUTS ADAPTATIFS (runner.py TIMEOUT_TABLE) -- V9
| Famille | code | debug | reasoning | _default |
|---|---|---|---|---|
| phi4 | 900s | 1200s | 1800s | 2400s |
| qwen3 | 1200s | 1800s | 2400s | 3600s |
| qwen2 | 600s | 900s | 1200s | 1200s |
| deepseek | 1800s | 2400s | 3600s | 4800s |
| gemma4 | 1200s | 1800s | 2400s | 2400s |
| gemma3 | 600s | 900s | 1200s | 1200s |
| _gpu_default | 900s | | | |
| _cpu_default | **7200s** | | | | <- V9: 5400->7200 |

## API PUBLIQUE V2 -- NOUVEAUX EXPORTS

### recommender/profiles.py
- TARGET_THRESHOLDS : dict[str, dict[str, float]] -- seuils par target
- ProfileResult.best_model() -> Optional[ScoredModel]
- ProfileResult.meets_target(target='balanced') -> bool

### recommender/installer.py
- is_installed_locally(model_name: str) -> bool
  (subprocess ollama list, False sur toute exception)

### detect/models_catalog.py
- MAX_RUN_GPU_CANDIDATES = 8
- MAX_RUN_CPU_CANDIDATES = 4
- filter_for_hardware(candidates, profile, mode='run') :
    mode='run' -> GPU tri VRAM asc [:8] + CPU tri RAM asc [:4]
    mode='novice' -> tri pull_count desc [:20] (INCHANGE)
    mode='expert' -> tri pull_count desc (INCHANGE)

### cli.py
- cmd_run(args) : commande adaptative complete
- build_parser() : ajoute subparser 'run' avec 4 args
- dispatch['run'] = cmd_run
- _import_recommender() -> tuple[5] (etait tuple[2])
- gemma4 : x4 (blocs thinking volumineux)
- phi4 : x3
- qwen3 : x4 (V9 FIX-1 : anciennement x3)
- gemma3 : x2
- default : x1
- is_reasoning=True : multiplier x2 en plus

## SEUILS SECURITE (runner.py) -- V9
- RAM_FREE_MIN_MB = 3500 (V9: 3000->3500 -- skip modele si RAM libre < 3.5 GB)
- OLLAMA_RAM_MAX_MB = 11000 (V9: 13000->11000 -- skip si Ollama RAM > 11 GB apres warmup)
- GPU_TEMP_WARN_C = 85 (warning log)
- GPU_TEMP_CRIT_C = 92 (abort benchmark)

## FAMILLES RECONNUES (_detect_family) -- V9
phi4 (inclut phi3) | qwen3 | qwen2 | deepseek | gemma4 (inclut e4b) | gemma3 | default

## PATTERNS REASONING (_is_reasoning_model)
"qwen3:" | "deepseek-r1" | "reasoning" | "phi4-mini-reasoning"

## CATALOGUE MODELES (models_catalog.py)
- Source : https://ollama.com/api/models?q=&limit=200&sort=featured
- Cache : ~/.modelfit/catalog_cache.json (TTL 24h)
- Filtrage VRAM : estimated_vram <= vram_free * 0.90
- Filtrage RAM CPU : estimated_ram <= ram_total * 0.70
- Mode novice : max 20 candidats, exclusion tags deprecated/experimental/unsafe
- MoE detection : familles qwen3/mixtral/deepseek-moe ou "a3b" dans le nom -> VRAM x0.20

## FEUILLE DE ROUTE
### V1 -- TERMINEE (2026-04-26)
- detect/ + benchmark/ + recommender/ + cli.py + reporter.py
- 188 tests passes
- Profil seed #001 (Quadro M2000M)
- README + LICENSE MIT + run.ps1 + run.sh

### V2 -- Communaute
- modelfit contribute -> PR automatique GitHub
- Matching sans benchmark si profil connu dans community/
- Site statique depuis community/
- Badge README "Tested on Modelfit"

### V3 -- Avance
- Support ROCm (AMD GPU)
- Support Apple Metal (M1/M2/M3)
- API HTTP locale (modelfit serve)
- Integration CI/CD

## PROCHAINES ACTIONS SUGGEREES
1. git init + GitHub + tag v1.0.0
2. Completer profil #001 avec vrais scores GPU overnight (bench_gpu_FINAL_*.csv)
3. Re-tester gemma4:e2b a conditions egales vs qwen2.5-coder:3b (baseline LCCA)
4. Optimiser duree tests : fast_mode flag pour bypasser sleeps en CI
