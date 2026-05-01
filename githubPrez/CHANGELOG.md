# Changelog

All notable changes to Modelfit are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
Versioning: [Semantic Versioning](https://semver.org/spec/v2.0.0.html)

---

## [1.1.0] - 2026-04-29

### Added

**`modelfit run` — adaptive model selection (new flagship command)**
- New command `python cli.py run [--target fast|balanced|quality]`
- Detects hardware → fetches catalogue → tests candidates lightest-first →
  stops as soon as a model meets the target threshold
- Three targets: `fast` (> 8 tok/s), `balanced` (> 3 tok/s, default),
  `quality` (> 1.5 tok/s)
- `--auto-pull` : pull without confirmation prompt (non-interactive/CI mode)
- `--dry-run`   : show plan and candidate list without running inference
- `--full-bench`: run PRESET_CODING (3 runs) on the winner after quick selection

**`recommender/profiles.py`**
- `TARGET_THRESHOLDS` — target definitions (`min_tok_s` + `min_score`)
- `ProfileResult.best_model()` — returns top-scored model or `None`
- `ProfileResult.meets_target(target)` — adaptive loop stop criterion

**`recommender/installer.py`**
- `is_installed_locally(model_name)` — subprocess-based check via `ollama list`,
  works even when the Ollama API server is not running
  Normalises tags: `"qwen3"` → checks for `"qwen3:latest"`

**`detect/models_catalog.py`**
- `filter_for_hardware(mode="run")` — new mode:
  GPU candidates sorted by VRAM ascending (lightest first, less OOM risk)
  CPU candidates sorted by RAM ascending
  Cap: 8 GPU + 4 CPU candidates
- `MAX_RUN_GPU_CANDIDATES = 8`, `MAX_RUN_CPU_CANDIDATES = 4`
- Modes `"novice"` and `"expert"` behaviour unchanged

### Changed

**`benchmark/runner.py` — V9 corrections from run_benchmarkV9.ps1**
- `TOKEN_MULTIPLIERS["qwen3"]` : 3 → **4** (longer thinking blocks confirmed)
- `RAM_FREE_MIN_MB` : 3 000 → **3 500** MB
- `OLLAMA_RAM_MAX_MB` : 13 000 → **11 000** MB
- `_detect_family()` : `phi3` now maps to `phi4` family (`phi[34]` coverage)
- `gemma4:e4b` correctly detected as `gemma4` family
- `num_gpu` passed **explicitly** in every request: `0` (CPU) or `-1` (GPU)
- `temperature` : `0.6` for reasoning models, `0.0` for others
- `TIMEOUT_TABLE["qwen3"]["_default"]` : 2 400 → **3 600** s
- `TIMEOUT_TABLE["deepseek"]["_default"]` : 3 600 → **4 800** s
- `TIMEOUT_TABLE["_cpu_default"]` : 5 400 → **7 200** s (heavy CPU models)
- `TOKEN_MULTIPLIERS["deepseek"]` : now explicit `1` (no thinking blocks)
- `TOKEN_MULTIPLIERS["qwen2"]` : 2 new GPU model added — `qwen2.5-coder:3b`

**`cli.py`**
- `_import_recommender()` now returns 5 values (was 2):
  `rec_score, install_recommended, TARGET_THRESHOLDS, is_installed_locally, pull`
- All callers updated: `cmd_novice`, `cmd_expert`, `cmd_single`
- `build_parser()` : added `run` subparser with 4 arguments
- `dispatch["run"] = cmd_run`

### Tests

- **267 passed** (was 195) — 72 new tests
  - `TestV9Corrections` (7): locks V9 values against regression
  - `TestBestModel` (2): `ProfileResult.best_model()` edge cases
  - `TestMeetsTarget` (9): all target combinations + boundary values
  - `TestIsInstalledLocally` (6): subprocess mock, case, tag normalisation
  - `TestCatalogRunMode` (6): VRAM sort, RAM sort, caps, novice unchanged
  - `TestCmdRun` (8): dry-run, stop-early, no-winner, auto-pull, targets
  - Fixed: `test_qwen3_x3` → `test_qwen3_x4` (V9 correction)
  - Fixed: `TestCmdSingle` mocks updated to 5-value `_import_recommender`

---

## [1.0.0] - 2026-04-26

### Added

**Core modules**
- `detect/hardware.py` — GPU/VRAM/RAM/CPU/OS detection for Windows, Linux, macOS
  - Supports Nvidia CUDA, AMD ROCm, Apple Metal, Intel iGPU (display-only)
  - 6 hardware tiers: GPU_HIGH/MID/LOW · CPU_HIGH/MID/LOW
- `detect/ollama_check.py` — Ollama version, CUDA status, environment variable auditing
  - Detects `OLLAMA_NUM_GPU=0` and `CUDA_VISIBLE_DEVICES=NoDevFiles`
  - Generates actionable fix instructions per platform (PowerShell / bash)
- `detect/models_catalog.py` — Fetch latest models from ollama.com/library
  - 24-hour local cache in `~/.modelfit/catalog_cache.json`
  - Hardware-aware filtering: VRAM × 0.9 and RAM × 0.7 safety margins
  - MoE model detection (VRAM estimate × 0.20 for qwen3/mixtral families)

**Benchmark engine**
- `benchmark/prompts.py` — 18 prompts across 6 categories
- `benchmark/runner.py` — Execution engine V2
  - Adaptive timeouts per model family × prompt category
  - Token multipliers per family for thinking-block models
  - GPU temperature safety guard (warn 85°C, abort 92°C)
  - System RAM gate, Ollama RAM gate
  - Automatic Ollama restart on 500/terminated errors
  - Per-run response saving, `done_reason` tracking, `dry_run` mode
  - `eval_rate` fallback (Gemma4 missing field)

**Recommender**
- `recommender/profiles.py` — Score = 0.60×speed + 0.20×TTFT + 0.20×stability
  - Three recommendations: FAST / QUALITY / CODING
- `recommender/installer.py` — `ollama pull` with explicit confirmation gate

**CLI and reporting**
- `cli.py` — 5 commands: novice / expert / single / report / contribute
- `reporter.py` — JSON + self-contained HTML report

**Community**
- `results/community/quadro-m2000m-24gb-win11-001.json` — seed profile #001

**Tests**
- 188 tests, ~80s runtime
  - `test_detect.py`: 48 · `test_benchmark.py`: 82 · `test_recommender.py`: 46
  - `test_cli.py`: 30 · `test_reporter.py`: 23 (including XSS escaping)

### Key findings from seed benchmark (profile #001)

- `gemma4:e2b` : 38.4 tok/s on GPU_MID — fastest tier-1 model tested
- `qwen3:30b-a3b` (MoE) : 5.3 tok/s despite 18 GB RAM — only ~3B active params/token
- `phi4-mini` : OOM crash on 4 GB VRAM after prior model unload
- `OLLAMA_NUM_GPU=0` silently set system-wide → forced all inference to CPU-only
- Windows Task Manager: check "Compute" row, not "3D", for CUDA workloads

---

## [Unreleased]

### Planned for V1.2

- P2: OOM Recovery — auto-retry with GC + Ollama restart on crash
  (port of FIX-10 from run_benchmarkV9.ps1)
- P3: CPU strict mode — verify `vram_delta == 0` after warmup
- P4: add `qwen2.5-coder:3b` (GPU) and `qwen3-coder:30b-a3b-q4_K_M` (CPU) to catalog

### Planned for V2

- `modelfit contribute` → automatic GitHub PR
- Community profile matching without benchmark (if hardware already known)
- Static site generated from `results/community/`
- README badge: "Tested on Modelfit"

### Planned for V3

- AMD ROCm full support
- Apple Metal (M1/M2/M3) full support
- `modelfit serve` — local HTTP API
- CI/CD integration (benchmark a model in a GitHub Actions pipeline)
