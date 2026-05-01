# Contributing to Modelfit

Thank you for your interest! This document covers everything you need
to get started, whether you're fixing a typo or adding AMD ROCm support.

---

## Table of contents

- [Ways to contribute](#ways-to-contribute)
- [Development setup](#development-setup)
- [Running the tests](#running-the-tests)
- [Coding guidelines](#coding-guidelines)
- [Adding prompts](#adding-prompts)
- [Adding community profiles](#adding-community-profiles)
- [Commit message format](#commit-message-format)
- [Pull request checklist](#pull-request-checklist)

---

## Ways to contribute

### Share your benchmark results (easiest, most valuable)

Every unique hardware configuration helps the community skip benchmarks entirely.

```bash
# Run a benchmark
python cli.py novice

# Package your results
python cli.py contribute

# Follow the printed instructions to open a PR
```

Profile naming: `<gpu-slug>-<ram>gb-<os>-<YYYYMMDD>.json`
Example: `rtx3080-32gb-ubuntu-20260501.json`

### Report a bug

Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md).

Always include:
- OS, Python version, Ollama version
- Full error message and traceback
- Output of `ollama ps` (shows CPU/GPU mode)

### Request a feature

Use the [feature request template](.github/ISSUE_TEMPLATE/feature_request.md).

### Write code

See [Development setup](#development-setup) below.

---

## Development setup

```bash
git clone https://github.com/YOUR_USERNAME/modelfit
cd modelfit

# Create virtual environment
python -m venv .venv

# Activate
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Running the tests

```bash
# All tests
pytest tests/ -v

# One file
pytest tests/test_benchmark.py -v

# One test class
pytest tests/test_benchmark.py::TestAdaptiveTimeout -v

# Expected result: 188 passed in ~80s
```

> The ~80s runtime comes from `time.sleep()` calls in `runner.py`
> that simulate cooldown between runs. A `fast_mode` flag is planned.

---

## Coding guidelines

### Dependencies

| Module | Rule |
|---|---|
| `detect/` | **stdlib only** — zero external imports |
| `recommender/` | **stdlib only** — zero external imports |
| `benchmark/` | stdlib + optional `psutil` (guarded by `try/import`) |
| `cli.py` | stdlib + optional `rich` (guarded) |
| tests | `pytest` is the only required test dependency |

If you add an optional dependency, always guard it:
```python
try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False
```

### Naming

- Classes: `PascalCase`
- Functions and variables: `snake_case`
- Constants: `UPPER_SNAKE_CASE`
- Private functions: `_leading_underscore`

### Docstrings

Every public function and class needs a docstring:
```python
def get_adaptive_timeout(model: str, category: str, is_cpu: bool) -> int:
    """
    Return the appropriate inference timeout in seconds.

    Args:
        model:    Model name (e.g. "qwen3:4b")
        category: Prompt category (e.g. "reasoning")
        is_cpu:   True if no GPU is available

    Returns:
        Timeout in seconds, clamped to [120, 10800].
    """
```

### Encoding

- All `.py` files: UTF-8
- All `.ps1` and `.bat` files: **ASCII only** (Windows cmd.exe compatibility)

### Invariants (non-negotiable)

These rules apply to every PR, no exceptions:

1. Modelfit **never modifies** system environment variables
2. Modelfit **never pulls** a model without explicit `o/N` confirmation
3. Modelfit **never makes** a network request without logging it
4. A crash in one model **never stops** the benchmark for other models
5. **No writes** outside `~/.modelfit/` and `results/local/`

### _gpu_snap() signature

`_gpu_snap()` returns **4 values**: `(vram_used_mb, vram_total_mb, gpu_util_pct, temp_c)`.

Every mock in tests must pass 4 values:
```python
patch("benchmark.runner._gpu_snap", return_value=(500, 4096, 30, 55))
```

---

## Adding prompts

Edit `benchmark/prompts.py`:

```python
MY_PROMPT = Prompt(
    id="code_04",                  # unique slug: category_NN
    category="code",               # one of: code debug reasoning chat summarization multilingual
    title="Short human label",
    text="The full prompt text...",
    expected_min_tokens=150,       # min response length to count as valid
)
```

Then add it to `ALL_PROMPTS`:
```python
ALL_PROMPTS: list[Prompt] = [
    # ... existing prompts ...
    MY_PROMPT,
]
```

And write at least one test in `tests/test_benchmark.py`.

---

## Adding community profiles

### Via the CLI (recommended)

```bash
python cli.py contribute
```

### Manually

Create `results/community/<profile-id>.json`:

```json
{
  "profile_id": "rtx3080-32gb-ubuntu-20260501",
  "date": "2026-05-01",
  "modelfit_version": "1.0.0",
  "hardware": {
    "gpu": "Nvidia RTX 3080",
    "gpu_backend": "cuda",
    "vram_total_mb": 10240,
    "vram_free_mb": 9000,
    "ram_total_gb": 32,
    "cpu": "AMD Ryzen 9 5900X",
    "os": "Ubuntu 22.04",
    "tier": "GPU_HIGH"
  },
  "ollama": {
    "version": "0.21.2",
    "cuda_active": true
  },
  "results": [
    {
      "model": "qwen3:8b",
      "tok_s_avg": 65.4,
      "ttft_ms_avg": 180,
      "vram_mb_avg": 5200,
      "error_count": 0
    }
  ],
  "recommendation": {
    "FAST": "qwen3:8b",
    "QUALITY": "qwen3:30b",
    "CODING": "qwen3-coder:8b"
  },
  "contributed_by": "anonymous"
}
```

---

## Commit message format

```
type: short description (imperative mood, max 72 chars)

Optional body explaining the why, not the what.
```

**Types:**

| Type | When to use |
|---|---|
| `feat` | New feature or behaviour |
| `fix` | Bug fix |
| `test` | Adding or fixing tests |
| `docs` | Documentation only |
| `refactor` | Code change with no behaviour change |
| `chore` | Tooling, CI, dependencies |

**Examples:**
```
feat: add AMD ROCm detection in hardware.py
fix: _gpu_snap returns 4 values, update all mocks in test_benchmark.py
docs: add Apple M3 Pro community profile
test: cover adaptive timeout edge cases for deepseek family
chore: add GitHub Actions CI workflow
```

---

## Pull request checklist

Before opening a PR, verify:

- [ ] `pytest tests/ -v` passes (all 188 tests)
- [ ] New functions have docstrings
- [ ] New features have tests
- [ ] No new mandatory dependencies added
- [ ] `_gpu_snap()` mocks use 4 values if added/modified
- [ ] `_ram_free_mb` is mocked in any test that calls `run()` directly
- [ ] ASCII-only in `.ps1` / `.bat` files
- [ ] Invariants respected (no env var writes, no silent pulls, no silent network)
- [ ] PR title follows commit format: `type: description`
- [ ] PR description explains the *why*, not just the *what*

---

## Questions?

Open a [Discussion](../../discussions) — no question is too basic.
