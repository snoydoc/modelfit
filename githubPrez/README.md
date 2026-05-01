<div align="center">

# 🎯 Modelfit

### Stop guessing. Start measuring.

*The only LLM benchmark that runs on YOUR hardware — not a data center.*

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://python.org)
[![Ollama](https://img.shields.io/badge/Ollama-required-orange.svg)](https://ollama.com)
[![Tests](https://img.shields.io/badge/tests-267%20passed-brightgreen.svg)](tests/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

</div>

---

## The problem

Every LLM benchmark you find online was measured on a data center GPU.
They tell you nothing about what will actually run at 40 tok/s on *your* laptop
with 4 GB VRAM and 24 GB RAM.

Meanwhile you install a model, wait 10 minutes for it to load, get 0.8 tok/s,
and wonder what went wrong.

**Modelfit measures your machine, with your constraints, and tells you exactly
which model fits.**

---

## What it looks like

### The adaptive mode — `modelfit run`

```
$ python cli.py run --target balanced

  Detecting hardware...
  Windows 11 | Intel Xeon (8 cores) | RAM 14/24 GB free
  GPU: Quadro M2000M | VRAM: 782 MB free | Tier: GPU_MID

  Fetching compatible models (sorted lightest → heaviest)...
  Catalog: 187 total | 12 compatible

  Target   : balanced (>= 3.0 tok/s, score >= 0.45)
  Candidates (10):
    [ 1] [GPU] gemma4:e2b                             ~ 1580 MB
    [ 2] [GPU] qwen2.5-coder:3b                       ~ 2000 MB
    [ 3] [GPU] qwen3:4b                               ~ 2865 MB
    [ 4] [GPU] gemma3:4b                              ~ 3300 MB
    [ 5] [CPU] qwen3:8b                               ~ 5200 MB

  ──────────────────────────────────────────────────────
  Testing : gemma4:e2b (already installed)
  Running quick benchmark (3 prompts x 1 run)...
  → 38.4 tok/s | score 0.87 | [fast]

  ✓ Target 'balanced' met ! Stopping search.

  ============================================================
  RECOMMENDATION
  ============================================================

  Model   : gemma4:e2b
  Speed   : 38.4 tok/s [fast]
  Score   : 0.87 / 1.00
  VRAM    : 1580 MB
```

### The classic mode — `modelfit novice`

```
$ python cli.py novice

  Detecting hardware...
  GPU: Quadro M2000M | VRAM: 782 MB free | Tier: GPU_MID

  Running quick benchmark on top 5 candidates...

  ============================================================
  RECOMMENDATIONS
  ============================================================

  FAST       gemma4:e2b                          38.4 tok/s
             best overall score for daily use and chat

  QUALITY    qwen3:30b-a3b                        5.3 tok/s
             largest usable model for complex tasks (MoE)

  CODING     gemma4:e2b                          38.4 tok/s
             best score on code + debug prompts

  Download and install gemma4:e2b? [o/N]
```

---

## Quick start

**Prerequisites:** Python 3.11+ and [Ollama](https://ollama.com/download) installed and running.

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/modelfit
cd modelfit

# 2. No mandatory install (stdlib only)
# Optional: pip install psutil   (accurate RAM monitoring)

# 3. Run — adaptive mode (recommended)
python cli.py run

# Or the classic guided mode
python cli.py novice
```

**Windows:**
```powershell
.\run.ps1 run
```

**Linux / macOS:**
```bash
./run.sh run
```

---

## Six commands

| Command | What it does |
|---|---|
| `run` | **Adaptive selection** — detects → filters → tests lightest first → stops when good enough |
| `novice` | Classic guided mode — benchmark top candidates → recommend → install |
| `expert` | Choose models, prompts, runs — full benchmark, full control |
| `single --model qwen3:4b` | Benchmark one specific model |
| `report --last` | Display last benchmark results |
| `contribute` | Package your results for the community |

### `run` target options

```bash
python cli.py run --target fast       # > 8 tok/s  — real-time interactive chat
python cli.py run --target balanced   # > 3 tok/s  — default, good all-around
python cli.py run --target quality    # > 1.5 tok/s — prioritise model size over speed
python cli.py run --auto-pull         # pull models without confirmation prompt
python cli.py run --dry-run           # show the plan without running inference
python cli.py run --full-bench        # full PRESET_CODING benchmark on the winner
```

---

## How `modelfit run` works

```
Phase 1 — Environment
  hardware.detect()     → tier, VRAM free, RAM
  ollama_check()        → version, GPU active, env vars
  → if broken: print fix instructions, exit

Phase 2 — Catalogue
  catalog.fetch(mode="run")
  → filter VRAM ≤ 90% available
  → sort GPU candidates by VRAM ascending (lightest first)
  → sort CPU candidates by RAM ascending
  → cap: 8 GPU + 4 CPU candidates

Phase 3 — Adaptive loop
  for each candidate (lightest → heaviest):
    a. is_installed_locally() → pull if absent
    b. bench_run(PRESET_QUICK, num_runs=1)   # ~2–4 min per model
    c. score() → meets_target(target)?
       YES → STOP, winner found
       NO  → try next candidate

Phase 4 — Optional full bench (--full-bench)
  bench_run(PRESET_CODING, num_runs=3)   # ~15–30 min

Phase 5 — Report
  "Your machine: gemma4:e2b (38.4 tok/s, score 0.87/1.00)"
```

---

## Benchmark categories

6 categories × 3 prompts = **18 prompts total**

| Category | What it tests |
|---|---|
| `code` | Function writing, class hierarchy, sorting algorithms |
| `debug` | Bug fixing, stack trace analysis, async code review |
| `reasoning` | Algorithm complexity, architecture decisions |
| `chat` | Explanation, simplification, clarification |
| `summarization` | Document summary, action items, compression |
| `multilingual` | FR↔EN translation, bilingual response, grammar |

**Presets:** `quick` (3) · `coding` (6) · `full` (18) · any category name

---

## How scoring works

```
Score = 0.60 × tok/s        (speed)
      + 0.20 × TTFT          (time-to-first-token, lower = better)
      + 0.20 × stability     (consistency across runs)
```

All values are min-max normalised within the session.
Three recommendations are produced:

| Role | Logic |
|---|---|
| **FAST** | Best overall score — daily use, interactive chat |
| **QUALITY** | Largest model still usable (≥ 1.5 tok/s) — complex tasks |
| **CODING** | Best score on `code` + `debug` prompts specifically |

`modelfit run` uses a fourth mode — **target-based** — which stops as soon as
a model crosses the speed and score thresholds you chose.

---

## Hardware tiers

| Tier | Condition | Typical models |
|---|---|---|
| `GPU_HIGH` | VRAM free ≥ 6 GB | 7B+ full GPU |
| `GPU_MID` | VRAM free 3–6 GB | 3–4B full GPU, 7B hybrid |
| `GPU_LOW` | VRAM free 1–3 GB | 2–3B only |
| `CPU_HIGH` | RAM ≥ 32 GB, no GPU | 14B+ CPU |
| `CPU_MID` | RAM 16–32 GB, no GPU | 7–8B CPU |
| `CPU_LOW` | RAM < 16 GB, no GPU | 3–4B CPU only |

---

## Runner safety features

| Feature | Behaviour |
|---|---|
| **Adaptive timeouts** | `phi4` code → 900s · `deepseek` reasoning → 4800s · CPU default → 7200s |
| **Token multipliers** | `gemma4` ×4, `qwen3` ×4, `phi4` ×3 — thinking-block models need room |
| **GPU temp guard** | Warn at 85°C · abort benchmark at 92°C |
| **RAM gate** | Skip model if system RAM free < 3 500 MB |
| **Ollama RAM gate** | Skip if Ollama process RAM > 11 000 MB after warmup |
| **`num_gpu` explicit** | `num_gpu=0` (CPU) or `-1` (GPU) passed in every request |
| **Temperature** | `0.6` for reasoning models · `0.0` for others |
| **Dry run** | `--dry-run` prints full config without running inference |
| **Response saving** | Every LLM response saved to `responses/model__prompt__runN.txt` |
| **`done_reason` tracking** | Detects truncated (`length`) and empty responses |

---

## Community profiles

The `results/community/` folder is git-versioned. Each profile represents
a real benchmark run on real hardware.

**Profile #001 — Nvidia Quadro M2000M · 4 GB VRAM · 24 GB RAM · Windows 11**

| Model | tok/s | Tier | Notes |
|---|---|---|---|
| gemma4:e2b | **38.4** | GPU | Champion — FAST + CODING |
| qwen3:30b-a3b | **5.3** | CPU | MoE surprise — only ~3B active params |
| qwen3:4b | 8.2 | GPU | Solid fallback |
| deepseek-r1:8b | 3.7 | CPU | Best reasoning 8B |
| phi4-mini | SKIP | — | OOM on 4 GB VRAM |

*If your hardware is already in the community database,
Modelfit can recommend without running a benchmark at all.*

**Add your profile:**
```bash
python cli.py contribute
```

---

## GPU troubleshooting

If Ollama shows 0% GPU usage, Modelfit's `ollama_check` module
detects the most common culprits automatically:

```bash
python cli.py run
# Modelfit checks and reports env issues:
# [FIX REQUIRED] OLLAMA_NUM_GPU=0 → forces CPU-only mode
# [FIX REQUIRED] CUDA_VISIBLE_DEVICES=NoDevFiles → blocks CUDA
```

> **Note for Windows users:** Task Manager shows 0% on the "3D" row for
> CUDA workloads. Look at the **"Compute"** row instead — that's where
> Ollama appears.

---

## Architecture

```
modelfit/
├── cli.py                  Entry point (6 commands)
├── reporter.py             JSON + self-contained HTML reports
├── detect/
│   ├── hardware.py         GPU/VRAM/RAM/CPU/OS (Nvidia, AMD, Metal, Intel)
│   ├── ollama_check.py     Ollama version, CUDA status, env var issues
│   └── models_catalog.py   ollama.com/library fetch + 24h local cache
│                           mode="run": sorted by VRAM asc, cap 8 GPU + 4 CPU
├── benchmark/
│   ├── prompts.py          18 prompts across 6 categories
│   └── runner.py           Execution engine V2 with full safety guards
├── recommender/
│   ├── profiles.py         Scoring engine + FAST/QUALITY/CODING + meets_target()
│   └── installer.py        ollama pull + is_installed_locally() check
├── results/
│   ├── community/          Contributed profiles (git-versioned)
│   └── local/              Your results (.gitignored)
└── tests/                  267 tests, ~90s, stdlib + pytest only
```

---

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com/download) (`ollama serve` must be running)
- No mandatory external packages — **stdlib only**
- Optional: `psutil` (accurate RAM monitoring)

---

## What Modelfit will never do

1. **Never modify** environment variables on your system
2. **Never pull** a model without your explicit confirmation (`o/N`)
3. **Never make** a network request without telling you first
4. **Never crash** the whole benchmark if one model fails
5. **Never write** outside `~/.modelfit/` and `results/local/`

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

- **Bug?** → [Open an issue](.github/ISSUE_TEMPLATE/bug_report.md)
- **Idea?** → [Feature request](.github/ISSUE_TEMPLATE/feature_request.md)
- **New hardware profile?** → `python cli.py contribute` then open a PR

---

## License

[MIT](LICENSE) — free to use, modify, and distribute.

---

<div align="center">

Built at 2 AM with a Nvidia Quadro M2000M and a lot of coffee. ☕

*If Modelfit saved you time, consider starring the repo and contributing your hardware profile.*

</div>
