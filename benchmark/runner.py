"""
benchmark/runner.py
Runs prompts against a local Ollama instance and measures performance.
Handles GPU/CPU detection, crash recovery, and incremental saving.

V2 additions (inspired by run_benchmarkV8.ps1):
  - Adaptive timeouts per model family + prompt type
  - Token multipliers per family (Gemma4 x4, Qwen3 x4, Phi4 x3 -- thinking blocks)
  - GPU temperature safety cutoff + RAM free threshold
  - Per-run response saved to disk (responses/model__prompt__runN.txt)
  - done_reason tracking (stop / length / empty)
  - WhatIf / dry-run mode (validate config without inference)
  - num_gpu passed explicitly in every request (0=CPU, -1=GPU)
  - temperature=0.6 for reasoning models, 0 for others

V9 corrections (from run_benchmarkV9.ps1):
  - FIX-1: qwen3 token multiplier 3 -> 4
  - FIX-3: RAM_FREE_MIN_MB 3000 -> 3500, OLLAMA_RAM_MAX_MB 13000 -> 11000
  - FIX-3: phi[34] regex covers phi3 family too
  - FIX-7: gemma4:e4b family detection correct
  - C4: num_gpu explicit in warmup AND inference requests
  - C5: temperature differentiated by reasoning flag

Pure stdlib -- zero external dependencies.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Optional

from benchmark.prompts import Prompt, ALL_PROMPTS, get_preset


OLLAMA_API = "http://localhost:11434"
DEFAULT_RUNS       = 3
DEFAULT_NUM_PREDICT = 512

# Safety thresholds (updated to V9 values)
GPU_TEMP_WARN_C  = 85
GPU_TEMP_CRIT_C  = 92
RAM_FREE_MIN_MB  = 3_500   # V9: 3000 -> 3500
OLLAMA_RAM_MAX_MB = 11_000  # V9: 13000 -> 11000

# ---------------------------------------------------------------------------
#  Adaptive timeouts  (seconds)  -- model family x prompt type
#  Source: run_benchmarkV9.ps1 $script:TimeoutTable
#  V9: _cpu_default 5400 -> 7200 (modeles lourds CPU, ex qwen3:30b)
# ---------------------------------------------------------------------------
TIMEOUT_TABLE: dict[str, dict[str, int]] = {
    "phi4":     {"code": 900,  "debug": 1200, "reasoning": 1800, "_default": 2400},
    "qwen3":    {"code": 1200, "debug": 1800, "reasoning": 2400, "_default": 3600},
    "qwen2":    {"code": 600,  "debug": 900,  "reasoning": 1200, "_default": 1200},
    "deepseek": {"code": 1800, "debug": 2400, "reasoning": 3600, "_default": 4800},
    "gemma4":   {"code": 1200, "debug": 1800, "reasoning": 2400, "_default": 2400},
    "gemma3":   {"code": 600,  "debug": 900,  "reasoning": 1200, "_default": 1200},
    "_gpu_default": 900,
    "_cpu_default": 7200,   # V9: 5400 -> 7200 (qwen3:30b, deepseek:14b en CPU pur)
}

# ---------------------------------------------------------------------------
#  Token multipliers per family
#  Gemma4/Qwen3 use thinking blocks that consume tokens before answering.
#  Without multiplying num_predict, responses are empty or truncated.
#  Source: run_benchmarkV8.ps1 $script:TokenMultipliers
# ---------------------------------------------------------------------------
TOKEN_MULTIPLIERS: dict[str, int] = {
    "gemma4":  4,
    "phi4":    3,
    "qwen3":   4,      # V9 FIX-1: 3 -> 4 (thinking blocks plus longs que V8)
    "gemma3":  2,
    "deepseek": 1,     # V9 explicite : pas de thinking block, pas de multiplier
    "default": 1,
}

# Models that use reasoning/thinking (need 2x extra on top of multiplier)
REASONING_PATTERNS = ("qwen3:", "deepseek-r1", "reasoning", "phi4-mini-reasoning")


# ---------------------------------------------------------------------------
#  Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    """Single prompt x single run measurement."""
    model: str
    prompt_id: str
    prompt_category: str
    run_index: int

    # Timing
    total_ms: float = 0.0
    load_ms: float = 0.0
    eval_ms: float = 0.0
    prompt_ms: float = 0.0

    # Throughput
    tok_s: float = 0.0
    tokens_out: int = 0
    tokens_in: int = 0

    # Memory
    ram_before_mb: float = 0.0
    ram_after_mb: float = 0.0
    vram_before_mb: int = 0
    vram_after_mb: int = 0
    gpu_util_pct: int = 0
    gpu_temp_c: int = 0

    # Quality
    response_length: int = 0
    response_ok: bool = False
    done_reason: str = ""       # "stop" | "length" | "" (empty response)
    response_path: str = ""     # path to saved response file

    # Config used
    num_predict_used: int = 0
    tok_multiplier: int = 1
    timeout_sec: int = 0

    # Error
    error: str = ""

    @property
    def ram_delta_mb(self) -> float:
        return round(self.ram_after_mb - self.ram_before_mb, 1)

    @property
    def vram_delta_mb(self) -> int:
        return self.vram_after_mb - self.vram_before_mb

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "prompt_id": self.prompt_id,
            "prompt_category": self.prompt_category,
            "run_index": self.run_index,
            "total_ms": self.total_ms,
            "load_ms": self.load_ms,
            "eval_ms": self.eval_ms,
            "prompt_ms": self.prompt_ms,
            "tok_s": self.tok_s,
            "tokens_out": self.tokens_out,
            "tokens_in": self.tokens_in,
            "ram_before_mb": self.ram_before_mb,
            "ram_after_mb": self.ram_after_mb,
            "ram_delta_mb": self.ram_delta_mb,
            "vram_before_mb": self.vram_before_mb,
            "vram_after_mb": self.vram_after_mb,
            "vram_delta_mb": self.vram_delta_mb,
            "gpu_util_pct": self.gpu_util_pct,
            "gpu_temp_c": self.gpu_temp_c,
            "response_length": self.response_length,
            "response_ok": self.response_ok,
            "done_reason": self.done_reason,
            "response_path": self.response_path,
            "num_predict_used": self.num_predict_used,
            "tok_multiplier": self.tok_multiplier,
            "timeout_sec": self.timeout_sec,
            "error": self.error,
        }


@dataclass
class ModelResult:
    model: str
    tier: str = ""
    runs: list[RunResult] = field(default_factory=list)

    tok_s_avg: float = 0.0
    tok_s_min: float = 0.0
    tok_s_max: float = 0.0
    tok_s_std: float = 0.0
    ttft_avg_ms: float = 0.0
    ram_avg_mb: float = 0.0
    vram_avg_mb: float = 0.0
    error_count: int = 0
    empty_count: int = 0
    truncated_count: int = 0
    skipped: bool = False
    skip_reason: str = ""

    def compute_stats(self) -> None:
        good = [r for r in self.runs if r.tok_s > 0 and not r.error]
        if not good:
            self.error_count   = len([r for r in self.runs if r.error])
            self.empty_count   = len([r for r in self.runs if r.response_length == 0 and not r.error])
            self.truncated_count = len([r for r in self.runs if r.done_reason == "length"])
            return
        toks = [r.tok_s for r in good]
        self.tok_s_avg = round(sum(toks) / len(toks), 2)
        self.tok_s_min = round(min(toks), 2)
        self.tok_s_max = round(max(toks), 2)
        mean = self.tok_s_avg
        self.tok_s_std = round((sum((t - mean) ** 2 for t in toks) / len(toks)) ** 0.5, 2)
        ttfts = [r.load_ms + r.prompt_ms for r in good if r.load_ms + r.prompt_ms > 0]
        if ttfts:
            self.ttft_avg_ms = round(sum(ttfts) / len(ttfts), 1)
        rams  = [r.ram_after_mb  for r in good if r.ram_after_mb  > 0]
        vrams = [r.vram_after_mb for r in good if r.vram_after_mb > 0]
        if rams:  self.ram_avg_mb  = round(sum(rams)  / len(rams),  0)
        if vrams: self.vram_avg_mb = round(sum(vrams) / len(vrams), 0)
        self.error_count     = len([r for r in self.runs if r.error])
        self.empty_count     = len([r for r in self.runs if r.response_length == 0 and not r.error])
        self.truncated_count = len([r for r in self.runs if r.done_reason == "length"])

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "tier": self.tier,
            "tok_s_avg": self.tok_s_avg,
            "tok_s_min": self.tok_s_min,
            "tok_s_max": self.tok_s_max,
            "tok_s_std": self.tok_s_std,
            "ttft_avg_ms": self.ttft_avg_ms,
            "ram_avg_mb": self.ram_avg_mb,
            "vram_avg_mb": self.vram_avg_mb,
            "error_count": self.error_count,
            "empty_count": self.empty_count,
            "truncated_count": self.truncated_count,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "runs": [r.to_dict() for r in self.runs],
        }


@dataclass
class BenchmarkSession:
    started_at: str = ""
    finished_at: str = ""
    models: list[ModelResult] = field(default_factory=list)
    ollama_version: str = ""
    hardware_summary: str = ""

    def to_dict(self) -> dict:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "ollama_version": self.ollama_version,
            "hardware_summary": self.hardware_summary,
            "models": [m.to_dict() for m in self.models],
        }


# ---------------------------------------------------------------------------
#  Model family detection
# ---------------------------------------------------------------------------

def _detect_family(model_name: str) -> str:
    name = model_name.lower()
    # V9 FIX-3: regex phi[34] -- phi3 et phi4 mappes sur meme famille
    if "phi4" in name or "phi3" in name: return "phi4"
    if "qwen3" in name:                  return "qwen3"
    if "qwen2" in name:                  return "qwen2"
    if "deepseek" in name:               return "deepseek"
    # V9 FIX-7: gemma4:e4b detecte correctement (match sur 'gemma4' avant 'gemma3')
    if "gemma4" in name:                 return "gemma4"
    if "gemma3" in name:                 return "gemma3"
    return "default"


def _is_reasoning_model(model_name: str) -> bool:
    name = model_name.lower()
    return any(p in name for p in REASONING_PATTERNS)


def get_adaptive_timeout(model_name: str, prompt_category: str, is_cpu: bool) -> int:
    """
    Return the appropriate timeout (seconds) for a model x prompt combination.
    Inspired by run_benchmarkV8.ps1 Get-AdaptiveTimeout.
    """
    family = _detect_family(model_name)
    table  = TIMEOUT_TABLE.get(family, {})

    # Try exact category match first, then _default within family
    resolved = table.get(prompt_category) or table.get("_default")

    if not resolved:
        resolved = TIMEOUT_TABLE["_cpu_default"] if is_cpu else TIMEOUT_TABLE["_gpu_default"]

    return max(120, min(10800, resolved))


def get_token_multiplier(model_name: str, is_reasoning: bool) -> int:
    """
    Return num_predict multiplier for this model.
    Thinking-block models need 3-4x the base to avoid empty/truncated responses.
    """
    family = _detect_family(model_name)
    mult   = TOKEN_MULTIPLIERS.get(family, TOKEN_MULTIPLIERS["default"])
    if is_reasoning:
        mult *= 2
    return mult


# ---------------------------------------------------------------------------
#  GPU snapshot
# ---------------------------------------------------------------------------

def _find_nsmi() -> Optional[str]:
    for c in [r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe", "nvidia-smi"]:
        try:
            r = subprocess.run([c, "--version"], capture_output=True, timeout=4)
            if r.returncode == 0:
                return c
        except Exception:
            pass
    return None

_NSMI_PATH: Optional[str] = _find_nsmi()


def _gpu_snap() -> tuple[int, int, int, int]:
    """Return (vram_used_mb, vram_total_mb, gpu_util_pct, temp_c)."""
    if not _NSMI_PATH:
        return 0, 0, 0, 0
    try:
        r = subprocess.run(
            [_NSMI_PATH,
             "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, errors="replace",
        )
        parts = [p.strip() for p in r.stdout.strip().split(",")]
        if len(parts) >= 4:
            return int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    except Exception:
        pass
    return 0, 0, 0, 0


def _check_gpu_safety(log: Callable[[str], None]) -> bool:
    """
    Return False and log a critical warning if GPU temperature exceeds threshold.
    Inspired by V8 GPU_TEMP_CRIT check.
    """
    _, _, _, temp = _gpu_snap()
    if temp >= GPU_TEMP_CRIT_C:
        log(f"  [CRITICAL] GPU temperature {temp}C >= {GPU_TEMP_CRIT_C}C -- stopping benchmark")
        return False
    if temp >= GPU_TEMP_WARN_C:
        log(f"  [WARNING] GPU temperature {temp}C >= {GPU_TEMP_WARN_C}C")
    return True


# ---------------------------------------------------------------------------
#  RAM snapshot
# ---------------------------------------------------------------------------

def _ram_snap() -> float:
    """Return RAM used by ollama processes (MB)."""
    try:
        import psutil
        return round(sum(
            p.memory_info().rss for p in psutil.process_iter(["name", "memory_info"])
            if "ollama" in (p.info["name"] or "").lower()
        ) / (1024 * 1024), 1)
    except ImportError:
        pass
    try:
        import platform
        if platform.system() == "Windows":
            r = subprocess.run(
                ["wmic", "process", "where", "name like '%ollama%'",
                 "get", "WorkingSetSize", "/format:csv"],
                capture_output=True, text=True, timeout=6, errors="replace",
            )
            total = sum(
                int(line.strip().split(",")[-1])
                for line in r.stdout.splitlines()
                if line.strip() and not line.startswith("Node")
                and line.strip().split(",")[-1].isdigit()
            )
            return round(total / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def _ram_free_mb() -> int:
    """Return free system RAM in MB."""
    try:
        import psutil
        return int(psutil.virtual_memory().available / (1024 * 1024))
    except ImportError:
        pass
    try:
        import platform
        if platform.system() == "Windows":
            r = subprocess.run(
                ["wmic", "OS", "get", "FreePhysicalMemory", "/value"],
                capture_output=True, text=True, timeout=5,
            )
            for line in r.stdout.splitlines():
                if line.startswith("FreePhysicalMemory="):
                    return int(line.split("=")[1].strip()) // 1024
        else:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 99_999


# ---------------------------------------------------------------------------
#  Response saving
# ---------------------------------------------------------------------------

def _save_response(
    save_dir: str,
    model: str,
    prompt_id: str,
    run_index: int,
    content: str,
    done_reason: str,
) -> str:
    """
    Save raw LLM response to disk.
    Filename: <model>__<prompt_id>__run<N>.txt
    Returns the file path, or '' on failure.
    Inspired by V8 Save-ResponseToFile.
    """
    if not save_dir or not content:
        return ""
    try:
        os.makedirs(save_dir, exist_ok=True)
        safe_model = model.replace(":", "_").replace("/", "_").replace("\\", "_")
        fname = f"{safe_model}__{prompt_id}__run{run_index}.txt"
        path  = os.path.join(save_dir, fname)
        header = (
            f"MODEL     : {model}\n"
            f"PROMPT    : {prompt_id}\n"
            f"RUN       : {run_index}\n"
            f"DONE_RSN  : {done_reason}\n"
            f"LENGTH    : {len(content)} chars\n"
            f"{'=' * 80}\n\n"
        )
        with open(path, "w", encoding="utf-8") as f:
            f.write(header + content)
        return path
    except Exception:
        return ""


# ---------------------------------------------------------------------------
#  Ollama API helpers
# ---------------------------------------------------------------------------

def _http_post(url: str, payload: dict, timeout: int) -> tuple[Optional[dict], str]:
    try:
        body = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace")), ""
    except urllib.error.HTTPError as e:
        body_text = ""
        try:    body_text = e.read().decode("utf-8", errors="replace")
        except: pass
        return None, f"HTTP {e.code}: {body_text or e.reason}"
    except urllib.error.URLError as e:
        return None, f"URLError: {e.reason}"
    except Exception as e:
        return None, str(e)


def _calc_tok_s(resp: dict) -> float:
    """eval_rate fallback -- Gemma4 omits eval_rate."""
    rate = resp.get("eval_rate")
    if rate and float(rate) > 0:
        return round(float(rate), 2)
    count    = resp.get("eval_count",    0)
    duration = resp.get("eval_duration", 0)
    if count and duration and duration > 0:
        return round(count / (duration / 1e9), 2)
    return 0.0


def _restart_ollama(log: Callable[[str], None]) -> bool:
    log("  [RESTART] Killing ollama...")
    import platform
    if platform.system() == "Windows":
        subprocess.run(["taskkill", "/F", "/IM", "ollama.exe", "/T"], capture_output=True)
        subprocess.run(["taskkill", "/F", "/IM", "ollama_llm_server.exe", "/T"], capture_output=True)
    else:
        subprocess.run(["pkill", "-f", "ollama"], capture_output=True)
    time.sleep(5)
    log("  [RESTART] Starting ollama serve...")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        time.sleep(2)
        try:
            with urllib.request.urlopen(
                urllib.request.Request(f"{OLLAMA_API}/api/version"), timeout=3
            ):
                log("  [RESTART] Ollama ready.")
                time.sleep(4)
                return True
        except Exception:
            pass
    log("  [RESTART] Failed.")
    return False


def _warmup(model: str, api_url: str, is_cpu: bool,
            log: Callable[[str], None]) -> bool:
    # V9 C4: num_gpu explicite des le warmup
    payload = {
        "model": model, "prompt": "hi", "stream": False,
        "options": {
            "num_predict": 5, "temperature": 0,
            "num_gpu": 0 if is_cpu else -1,
        },
    }
    for attempt in range(1, 3):
        resp, err = _http_post(f"{api_url}/api/generate", payload, timeout=180)
        if resp:
            return True
        log(f"  [WARMUP] Attempt {attempt} failed: {err}")
        if attempt == 1:
            _restart_ollama(log)
    return False


# ---------------------------------------------------------------------------
#  Core run logic
# ---------------------------------------------------------------------------

def _run_once(
    model: str,
    prompt: Prompt,
    run_index: int,
    api_url: str,
    num_predict: int,
    timeout: int,
    is_cpu: bool,
    is_reasoning: bool,
    response_save_dir: str,
    log: Callable[[str], None],
) -> RunResult:
    result = RunResult(
        model=model,
        prompt_id=prompt.id,
        prompt_category=prompt.category,
        run_index=run_index,
        num_predict_used=num_predict,
        timeout_sec=timeout,
    )

    vram_b, vram_total, gpu_b, temp_b = _gpu_snap()
    ram_b = _ram_snap()
    result.vram_before_mb = vram_b
    result.ram_before_mb  = ram_b
    log(f"      GPU before : {vram_b}/{vram_total} MB | {gpu_b}% | {temp_b}C")

    # Safety check before every run
    if not _check_gpu_safety(log):
        result.error = f"GPU_OVERHEAT_{temp_b}C"
        return result

    # V9 C5: temperature differenciee -- 0.6 pour reasoning, 0 sinon
    temperature = 0.6 if is_reasoning else 0.0

    # V9 C4: num_gpu passe explicitement dans chaque requete
    #   0  -> force CPU pur (CUDA masque)
    #  -1  -> Ollama decide (GPU si disponible)
    payload = {
        "model": model,
        "prompt": prompt.text,
        "stream": False,
        "options": {
            "num_predict": num_predict,
            "temperature": temperature,
            "seed": 42,
            "num_gpu": 0 if is_cpu else -1,
        },
    }

    sw_start = time.monotonic()

    # Two attempts with backoff (match V8 retry logic)
    resp_data, err = None, ""
    for attempt in range(1, 3):
        resp_data, err = _http_post(f"{api_url}/api/generate", payload, timeout)
        if resp_data:
            break
        log(f"    [ERR attempt {attempt}] {err}")
        if attempt < 2:
            backoff = 10 * attempt
            time.sleep(backoff)
            if "500" in err or "terminated" in err:
                _restart_ollama(log)
                # re-warmup
                try:
                    _http_post(f"{api_url}/api/generate",
                               {**payload, "prompt": "hi",
                                "options": {"num_predict": 5}}, 120)
                except Exception:
                    pass

    elapsed_ms = round((time.monotonic() - sw_start) * 1000, 1)
    result.total_ms = elapsed_ms

    vram_a, _, gpu_a, temp_a = _gpu_snap()
    ram_a = _ram_snap()
    result.vram_after_mb = vram_a
    result.gpu_util_pct  = gpu_a
    result.gpu_temp_c    = temp_a
    result.ram_after_mb  = ram_a
    log(f"      GPU after  : {vram_a}/{vram_total} MB | {gpu_a}% | {temp_a}C | delta {vram_a - vram_b:+} MB")

    if err and not resp_data:
        result.error = err
        log(f"    [RUN {run_index}] ERROR: {err}")
        return result

    if resp_data:
        result.tok_s         = _calc_tok_s(resp_data)
        result.tokens_out    = resp_data.get("eval_count", 0)
        result.tokens_in     = resp_data.get("prompt_eval_count", 0)
        result.load_ms       = round(resp_data.get("load_duration",            0) / 1e6, 1)
        result.eval_ms       = round(resp_data.get("eval_duration",            0) / 1e6, 1)
        result.prompt_ms     = round(resp_data.get("prompt_eval_duration",     0) / 1e6, 1)
        result.done_reason   = resp_data.get("done_reason", "")
        response_text        = resp_data.get("response", "")
        result.response_length = len(response_text)
        result.response_ok   = len(response_text) >= prompt.expected_min_tokens
        result.tok_multiplier = get_token_multiplier(model, is_reasoning)

        # Save response to disk
        if response_text:
            result.response_path = _save_response(
                response_save_dir, model, prompt.id,
                run_index, response_text, result.done_reason,
            )

        # Log warnings
        if result.response_length == 0:
            log(f"    [WARN] Empty response -- done_reason={result.done_reason} tokens_out={result.tokens_out}")
        elif result.done_reason == "length":
            log(f"    [WARN] Truncated (done_reason=length) -- suggest num_predict x2 = {num_predict * 2}")

        status = "OK" if not result.error else "ERR"
        log(
            f"    [RUN {run_index}] {status} : {result.tok_s} tok/s | "
            f"{result.total_ms:.0f}ms | load {result.load_ms:.0f}ms | "
            f"eval {result.eval_ms:.0f}ms | {result.tokens_out} tok | "
            f"len={result.response_length} | {result.done_reason}"
        )
    return result


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

@dataclass
class RunnerConfig:
    models: list[str]
    prompts: list[Prompt]
    num_runs: int = DEFAULT_RUNS
    num_predict: int = DEFAULT_NUM_PREDICT
    api_url: str = OLLAMA_API
    save_dir: str = ""              # incremental JSON saves
    response_save_dir: str = ""     # raw LLM response text files (NEW)
    dry_run: bool = False           # WhatIf mode: print config, no inference (NEW)
    on_log: Optional[Callable[[str], None]] = None
    on_progress: Optional[Callable[[str, str, int, int], None]] = None


def run(config: RunnerConfig) -> BenchmarkSession:
    """
    Run the full benchmark defined by config.
    V2: adaptive timeouts, token multipliers, response saving,
        GPU temp safety, RAM threshold, dry_run mode.
    """
    import datetime

    def log(msg: str) -> None:
        ts   = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        if config.on_log:
            config.on_log(line)

    # ------------------------------------------------------------------
    #  DRY RUN -- print config and return empty session
    # ------------------------------------------------------------------
    if config.dry_run:
        log("=== DRY RUN MODE -- no inference will be executed ===")
        for model in config.models:
            is_cpu       = False        # unknown in dry-run, show both
            is_reasoning = _is_reasoning_model(model)
            family       = _detect_family(model)
            mult         = get_token_multiplier(model, is_reasoning)
            for prompt in config.prompts:
                timeout = get_adaptive_timeout(model, prompt.category, is_cpu=False)
                np      = config.num_predict * mult
                log(
                    f"  [DRYRUN] {model:<45} | {prompt.id:<15} | "
                    f"timeout={timeout}s | num_predict={np} | "
                    f"family={family} | mult={mult}x | reasoning={is_reasoning}"
                )
        return BenchmarkSession(
            started_at=datetime.datetime.now().isoformat(),
            finished_at=datetime.datetime.now().isoformat(),
        )

    session = BenchmarkSession(started_at=datetime.datetime.now().isoformat())

    for model_idx, model in enumerate(config.models, 1):
        log("")
        log("=" * 60)
        log(f"  BENCHMARK : {model}  ({model_idx}/{len(config.models)})")
        log("=" * 60)

        # RAM safety gate
        free_mb = _ram_free_mb()
        if free_mb < RAM_FREE_MIN_MB:
            log(f"  [SKIP OOM-RISK] RAM free {free_mb} MB < {RAM_FREE_MIN_MB} MB")
            mr = ModelResult(model=model, skipped=True, skip_reason=f"ram_free_{free_mb}mb")
            session.models.append(mr)
            continue

        is_cpu       = False    # determined after vram snap below
        is_reasoning = _is_reasoning_model(model)
        family       = _detect_family(model)
        tok_mult     = get_token_multiplier(model, is_reasoning)

        vram_used, vram_total, _, _ = _gpu_snap()
        is_cpu = (vram_total == 0)
        mr = ModelResult(
            model=model,
            tier="CPU" if is_cpu else "GPU",
        )

        # Warmup
        log(f"  [WARMUP] Loading {model} (family={family} mult={tok_mult}x reasoning={is_reasoning})...")
        if not _warmup(model, config.api_url, is_cpu, log):
            log(f"  [SKIP] {model}: warmup failed")
            mr.skipped     = True
            mr.skip_reason = "warmup_failed"
            session.models.append(mr)
            continue
        log("  [WARMUP] OK")
        time.sleep(2)

        # Ollama RAM check after warmup
        ollama_ram = _ram_snap()
        if ollama_ram > OLLAMA_RAM_MAX_MB:
            log(f"  [SKIP OOM-RISK] Ollama RAM {ollama_ram:.0f} MB > {OLLAMA_RAM_MAX_MB} MB after warmup")
            mr.skipped     = True
            mr.skip_reason = f"ollama_ram_{int(ollama_ram)}mb"
            session.models.append(mr)
            continue

        # Prompts x Runs
        for prompt in config.prompts:
            log(f"  [PROMPT] {prompt.id} ({prompt.category})")

            # Adaptive timeout + token multiplier
            timeout    = get_adaptive_timeout(model, prompt.category, is_cpu)
            num_predict = config.num_predict * tok_mult
            log(f"    timeout={timeout}s | num_predict={num_predict} (base={config.num_predict} x {tok_mult})")

            for run_idx in range(1, config.num_runs + 1):
                log(f"    [RUN {run_idx}/{config.num_runs}]")

                run_result = _run_once(
                    model=model,
                    prompt=prompt,
                    run_index=run_idx,
                    api_url=config.api_url,
                    num_predict=num_predict,
                    timeout=timeout,
                    is_cpu=is_cpu,
                    is_reasoning=is_reasoning,
                    response_save_dir=config.response_save_dir,
                    log=log,
                )
                mr.runs.append(run_result)

                # GPU overheat abort
                if run_result.error and "GPU_OVERHEAT" in run_result.error:
                    log("  [ABORT] GPU overheat -- stopping benchmark")
                    mr.compute_stats()
                    session.models.append(mr)
                    session.finished_at = datetime.datetime.now().isoformat()
                    return session

                if "500" in run_result.error or "terminated" in run_result.error:
                    log(f"  [CRASH] Restarting Ollama after 500 on {model}...")
                    _restart_ollama(log)
                    break

                if config.on_progress:
                    config.on_progress(model, prompt.id, run_idx, config.num_runs)

                time.sleep(3)
            time.sleep(3)

        mr.compute_stats()
        log(
            f"  [DONE] {model} : avg {mr.tok_s_avg} tok/s | "
            f"empty={mr.empty_count} truncated={mr.truncated_count} errors={mr.error_count}"
        )
        session.models.append(mr)

        # Incremental JSON save
        if config.save_dir:
            os.makedirs(config.save_dir, exist_ok=True)
            safe  = model.replace(":", "_").replace("/", "_")
            path  = os.path.join(config.save_dir, f"bench_{safe}.json")
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(mr.to_dict(), f, indent=2)
                log(f"  [SAVE] {path}")
            except Exception as e:
                log(f"  [SAVE ERROR] {e}")

        time.sleep(8)

    session.finished_at = datetime.datetime.now().isoformat()
    return session


def quick_rank(session: BenchmarkSession) -> list[dict]:
    ranking = []
    for m in session.models:
        if m.skipped:
            continue
        ranking.append({
            "model":      m.model,
            "tier":       m.tier,
            "tok_s_avg":  m.tok_s_avg,
            "ttft_ms":    m.ttft_avg_ms,
            "vram_mb":    m.vram_avg_mb,
            "errors":     m.error_count,
            "empty":      m.empty_count,
            "truncated":  m.truncated_count,
        })
    ranking.sort(key=lambda x: x["tok_s_avg"], reverse=True)
    return ranking
