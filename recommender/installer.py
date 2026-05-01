"""
recommender/installer.py
Pulls Ollama models with a progress bar and explicit user confirmation.
INVARIANT: never pulls a model without confirmation (o/N prompt).
Pure stdlib -- zero external dependencies.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Callable, Optional


OLLAMA_API = "http://localhost:11434"


# ---------------------------------------------------------------------------
#  Progress display
# ---------------------------------------------------------------------------

def _bar(done: int, total: int, width: int = 30) -> str:
    """Return a text progress bar string."""
    if total <= 0:
        return "[" + "?" * width + "]   ?%"
    pct   = done / total
    filled = int(width * pct)
    bar   = "=" * filled + "-" * (width - filled)
    return f"[{bar}] {pct * 100:5.1f}%"


def _human_size(bytes_: int) -> str:
    """Convert bytes to human-readable string."""
    for unit in ("B", "KB", "MB", "GB"):
        if bytes_ < 1024:
            return f"{bytes_:.1f} {unit}"
        bytes_ /= 1024
    return f"{bytes_:.1f} TB"


# ---------------------------------------------------------------------------
#  Pull via subprocess (streaming output)
# ---------------------------------------------------------------------------

def _pull_subprocess(
    model: str,
    on_progress: Optional[Callable[[str], None]] = None,
) -> tuple[bool, str]:
    """
    Run `ollama pull <model>` as a subprocess.
    Captures and forwards stdout lines.
    Returns (success, error_message).
    """
    try:
        proc = subprocess.Popen(
            ["ollama", "pull", model],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        lines = []
        for line in proc.stdout:
            clean = line.rstrip()
            lines.append(clean)
            if on_progress:
                on_progress(clean)
            else:
                # Overwrite same line for pull progress
                print(f"\r  {clean:<70}", end="", flush=True)

        proc.wait(timeout=3600)   # 1 hour max for a 70B pull
        print()  # newline after progress

        if proc.returncode == 0:
            return True, ""
        return False, "\n".join(lines[-5:])   # last 5 lines as error context

    except subprocess.TimeoutExpired:
        proc.kill()
        return False, "Pull timed out after 1 hour"
    except FileNotFoundError:
        return False, "ollama binary not found in PATH"
    except Exception as e:
        return False, str(e)


# ---------------------------------------------------------------------------
#  Model presence check
# ---------------------------------------------------------------------------

def _is_installed(model: str, api_url: str = OLLAMA_API) -> bool:
    """Return True if the model is already present in `ollama list`."""
    try:
        req = urllib.request.Request(f"{api_url}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        installed = [m.get("name", "") for m in data.get("models", [])]
        # Normalise: "qwen3:4b" and "qwen3" match "qwen3:latest"
        model_base = model.rstrip(":latest") if model.endswith(":latest") else model
        for inst in installed:
            inst_base = inst.rstrip(":latest") if inst.endswith(":latest") else inst
            if inst_base == model_base or inst == model:
                return True
        return False
    except Exception:
        # API unreachable -- fall back to `ollama list`
        try:
            r = subprocess.run(
                ["ollama", "list"],
                capture_output=True, text=True, timeout=8,
            )
            return model.split(":")[0] in r.stdout
        except Exception:
            return False


def is_installed_locally(model_name: str) -> bool:
    """
    Return True if model_name is already installed in the local Ollama store.

    Uses 'ollama list' output via subprocess. Works even when the Ollama
    API server is not running (e.g. before 'ollama serve').

    Normalisation rules:
      - "qwen3"     -> checked as "qwen3:latest"
      - "qwen3:4b"  -> checked as-is
      - Case-insensitive comparison

    Returns False on any subprocess error (binary not found, timeout, etc.).
    """
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return False

        # Normalise : "qwen3" -> "qwen3:latest"
        name = model_name if ":" in model_name else f"{model_name}:latest"

        for line in result.stdout.splitlines()[1:]:   # skip header line
            parts = line.split()
            if parts and parts[0].lower() == name.lower():
                return True
        return False

    except Exception:
        return False


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def confirm_pull(model: str, estimated_size: str = "") -> bool:
    """
    Ask the user for explicit confirmation before pulling a model.
    Returns True if the user confirms, False otherwise.
    INVARIANT: always called before any pull.
    """
    size_str = f" (~{estimated_size})" if estimated_size else ""
    print(f"\n  Model to install : {model}{size_str}")
    try:
        answer = input("  Download and install? [o/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return answer in ("o", "oui", "y", "yes")


def pull(
    model: str,
    api_url: str = OLLAMA_API,
    skip_if_installed: bool = True,
    ask_confirmation: bool = True,
    estimated_size: str = "",
    on_progress: Optional[Callable[[str], None]] = None,
    quiet: bool = False,
) -> tuple[bool, str]:
    """
    Pull an Ollama model with progress display.

    Args:
        model:             Model name, e.g. "qwen3:4b"
        api_url:           Ollama API base URL
        skip_if_installed: If True, skip the pull if model already installed
        ask_confirmation:  If True (default), always ask before pulling
                           INVARIANT: set to False only in test / scripted mode
        estimated_size:    Human-readable size shown in the confirmation prompt
        on_progress:       Optional callback for progress lines
        quiet:             Suppress stdout if True

    Returns:
        (success: bool, message: str)
    """
    def log(msg: str) -> None:
        if not quiet:
            print(msg)

    # Check if already installed
    if skip_if_installed and _is_installed(model, api_url):
        log(f"  [OK] {model} already installed -- skipping pull")
        return True, "already_installed"

    # Confirmation gate -- INVARIANT
    if ask_confirmation:
        confirmed = confirm_pull(model, estimated_size)
        if not confirmed:
            log(f"  [SKIP] {model} -- cancelled by user")
            return False, "cancelled_by_user"

    log(f"\n  Pulling {model}...")

    success, err = _pull_subprocess(model, on_progress=on_progress)

    if success:
        log(f"  [OK] {model} installed successfully")
    else:
        log(f"  [FAIL] {model}: {err}")

    return success, err


def pull_many(
    models: list[str],
    api_url: str = OLLAMA_API,
    skip_if_installed: bool = True,
    ask_confirmation: bool = True,
    size_map: Optional[dict[str, str]] = None,
    on_progress: Optional[Callable[[str, str], None]] = None,
    quiet: bool = False,
) -> dict[str, tuple[bool, str]]:
    """
    Pull multiple models in sequence, asking confirmation for each.

    Args:
        models:      List of model names
        size_map:    Optional {model_name: "X GB"} for display
        on_progress: Optional callback(model_name, progress_line)

    Returns:
        {model_name: (success, message)} for each model
    """
    results: dict[str, tuple[bool, str]] = {}

    for i, model in enumerate(models, 1):
        if not quiet:
            print(f"\n  [{i}/{len(models)}] {model}")

        size = (size_map or {}).get(model, "")
        prog_cb = (lambda m: lambda line: on_progress(m, line))(model) if on_progress else None

        ok, msg = pull(
            model=model,
            api_url=api_url,
            skip_if_installed=skip_if_installed,
            ask_confirmation=ask_confirmation,
            estimated_size=size,
            on_progress=prog_cb,
            quiet=quiet,
        )
        results[model] = (ok, msg)

    return results


def install_recommended(
    recommendations: dict,
    size_map: Optional[dict[str, str]] = None,
    quiet: bool = False,
) -> dict[str, tuple[bool, str]]:
    """
    Install the models from a ProfileResult.recommendations dict.
    Deduplicates: if FAST == CODING, only pulls once.

    Args:
        recommendations: ProfileResult.recommendations (dict of Recommendation)
        size_map:        Optional size hints per model name
    """
    seen: set[str] = set()
    to_pull: list[str] = []

    for rec in recommendations.values():
        model = rec.model if hasattr(rec, "model") else rec.get("model")
        if model and model not in seen:
            seen.add(model)
            to_pull.append(model)

    if not quiet:
        print(f"\n  Models to install : {', '.join(to_pull)}")

    return pull_many(
        models=to_pull,
        skip_if_installed=True,
        ask_confirmation=True,
        size_map=size_map,
        quiet=quiet,
    )
