"""
detect/ollama_check.py
Checks Ollama installation, version, environment variables, and CUDA status.
Pure stdlib -- zero external dependencies.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional


OLLAMA_API = "http://localhost:11434"

# Variables that affect Ollama GPU behavior
OLLAMA_ENV_VARS = [
    "OLLAMA_NUM_GPU",
    "CUDA_VISIBLE_DEVICES",
    "OLLAMA_NEW_ENGINE",
    "OLLAMA_MODELS",
    "OLLAMA_GPU_OVERHEAD",
    "OLLAMA_DEBUG",
    "OLLAMA_HOST",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_NUM_PARALLEL",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
]

# Known bad values that silently disable GPU
BAD_ENV_VALUES = {
    "OLLAMA_NUM_GPU":        ["0"],
    "CUDA_VISIBLE_DEVICES":  ["NoDevFiles", "-1", ""],
}


# ---------------------------------------------------------------------------
#  Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class EnvIssue:
    variable: str
    current_value: str
    recommended_value: str
    severity: str           # "error" | "warning"
    description: str

    def to_dict(self) -> dict:
        return {
            "variable": self.variable,
            "current_value": self.current_value,
            "recommended_value": self.recommended_value,
            "severity": self.severity,
            "description": self.description,
        }


@dataclass
class OllamaCheck:
    installed: bool = False
    version: str = ""
    api_reachable: bool = False
    api_url: str = OLLAMA_API
    cuda_active: bool = False           # True if at least one model uses GPU layers
    loaded_models: list[dict] = field(default_factory=list)
    env_vars: dict[str, str] = field(default_factory=dict)
    env_issues: list[EnvIssue] = field(default_factory=list)
    models_dir: str = ""
    error: str = ""

    @property
    def gpu_ready(self) -> bool:
        """True if Ollama is installed, API reachable, and no blocking env issues."""
        blocking = [i for i in self.env_issues if i.severity == "error"]
        return self.installed and self.api_reachable and len(blocking) == 0

    def to_dict(self) -> dict:
        return {
            "installed": self.installed,
            "version": self.version,
            "api_reachable": self.api_reachable,
            "api_url": self.api_url,
            "cuda_active": self.cuda_active,
            "gpu_ready": self.gpu_ready,
            "loaded_models": self.loaded_models,
            "env_vars": self.env_vars,
            "env_issues": [i.to_dict() for i in self.env_issues],
            "models_dir": self.models_dir,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], timeout: int = 6) -> tuple[str, str]:
    """Run subprocess. Returns (stdout, stderr). Never raises."""
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        return r.stdout.strip(), r.stderr.strip()
    except Exception as e:
        return "", str(e)


def _http_get(url: str, timeout: int = 5) -> tuple[Optional[dict], str]:
    """GET a JSON endpoint. Returns (parsed_dict, error_string)."""
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return json.loads(body), ""
    except urllib.error.URLError as e:
        return None, str(e)
    except json.JSONDecodeError as e:
        return None, f"JSON parse error: {e}"
    except Exception as e:
        return None, str(e)


# ---------------------------------------------------------------------------
#  Detection steps
# ---------------------------------------------------------------------------

def _check_installed() -> tuple[bool, str]:
    """Return (installed, version_string)."""
    stdout, _ = _run(["ollama", "--version"])
    if stdout:
        # e.g. "ollama version is 0.21.2"
        parts = stdout.split()
        version = parts[-1] if parts else stdout
        return True, version
    return False, ""


def _check_api(api_url: str) -> bool:
    """Return True if the Ollama REST API responds."""
    data, err = _http_get(f"{api_url}/api/version", timeout=4)
    return data is not None


def _check_loaded_models(api_url: str) -> tuple[list[dict], bool]:
    """
    Call /api/ps to list currently loaded models.
    Returns (models_list, cuda_active).
    cuda_active = True if any model has GPU layers.
    """
    data, err = _http_get(f"{api_url}/api/ps", timeout=5)
    if not data:
        return [], False

    models = data.get("models", [])
    cuda_active = False
    result = []

    for m in models:
        details = m.get("details", {})
        size_vram = m.get("size_vram", 0)
        name = m.get("name", "?")
        processor = "GPU" if size_vram and int(size_vram) > 0 else "CPU"
        if processor == "GPU":
            cuda_active = True
        result.append({
            "name": name,
            "processor": processor,
            "size_vram_mb": size_vram // (1024 * 1024) if size_vram else 0,
            "expires_at": m.get("expires_at", ""),
        })

    return result, cuda_active


def _collect_env_vars() -> dict[str, str]:
    """Collect current values of all relevant Ollama environment variables."""
    found = {}
    for var in OLLAMA_ENV_VARS:
        val = os.environ.get(var)
        if val is not None:
            found[var] = val
    return found


def _check_env_issues(env_vars: dict[str, str]) -> list[EnvIssue]:
    """
    Identify known bad environment variable configurations.
    Returns a list of EnvIssue with severity 'error' or 'warning'.
    """
    issues: list[EnvIssue] = []

    for var, bad_vals in BAD_ENV_VALUES.items():
        val = env_vars.get(var, "")
        if val in bad_vals:
            if var == "OLLAMA_NUM_GPU":
                issues.append(EnvIssue(
                    variable=var,
                    current_value=val,
                    recommended_value="99",
                    severity="error",
                    description=(
                        "OLLAMA_NUM_GPU=0 forces CPU-only mode. "
                        "Ollama will ignore your GPU entirely. "
                        "Set to 99 to let Ollama use all available GPU layers."
                    ),
                ))
            elif var == "CUDA_VISIBLE_DEVICES":
                issues.append(EnvIssue(
                    variable=var,
                    current_value=val,
                    recommended_value="0",
                    severity="error",
                    description=(
                        f"CUDA_VISIBLE_DEVICES='{val}' blocks CUDA device detection. "
                        "Set to '0' (or the index of your Nvidia GPU) to enable it."
                    ),
                ))

    # OLLAMA_NEW_ENGINE=0 is a warning (old engine, less efficient)
    if env_vars.get("OLLAMA_NEW_ENGINE") == "0":
        issues.append(EnvIssue(
            variable="OLLAMA_NEW_ENGINE",
            current_value="0",
            recommended_value="1",
            severity="warning",
            description=(
                "OLLAMA_NEW_ENGINE=0 uses the legacy engine. "
                "The new engine (=1) has better GPU scheduling on Ollama >= 0.1.26."
            ),
        ))

    return issues


def _get_models_dir() -> str:
    """Return the directory where Ollama stores models."""
    # Explicit override
    custom = os.environ.get("OLLAMA_MODELS", "")
    if custom:
        return custom

    system = platform.system()
    if system == "Windows":
        base = os.environ.get("LOCALAPPDATA", "")
        return os.path.join(base, "Ollama", "models") if base else ""
    if system == "Darwin":
        return os.path.expanduser("~/.ollama/models")
    return os.path.expanduser("~/.ollama/models")


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def check(api_url: str = OLLAMA_API) -> OllamaCheck:
    """
    Run all Ollama checks and return an OllamaCheck object.

    Steps:
      1. Is ollama binary installed?
      2. Is the REST API reachable?
      3. Which models are loaded? Are they using GPU?
      4. What environment variables are set?
      5. Are there known bad configurations?
    """
    result = OllamaCheck(api_url=api_url)

    # 1 -- binary
    installed, version = _check_installed()
    result.installed = installed
    result.version = version

    if not installed:
        result.error = (
            "Ollama binary not found in PATH. "
            "Install from https://ollama.com/download"
        )
        return result

    # 2 -- API
    result.api_reachable = _check_api(api_url)

    # 3 -- loaded models + CUDA
    if result.api_reachable:
        models, cuda_active = _check_loaded_models(api_url)
        result.loaded_models = models
        result.cuda_active = cuda_active

    # 4 -- environment variables
    result.env_vars = _collect_env_vars()

    # 5 -- known issues
    result.env_issues = _check_env_issues(result.env_vars)

    # models dir
    result.models_dir = _get_models_dir()

    return result


def summary(ck: OllamaCheck) -> str:
    """One-line human-readable summary."""
    if not ck.installed:
        return "Ollama: NOT INSTALLED"

    api_str  = "API OK" if ck.api_reachable else "API unreachable"
    gpu_str  = "GPU ACTIVE" if ck.cuda_active else "CPU mode"
    issues   = f" | {len(ck.env_issues)} env issue(s)" if ck.env_issues else ""
    models   = f" | {len(ck.loaded_models)} model(s) loaded" if ck.loaded_models else ""

    return (
        f"Ollama {ck.version} | {api_str} | {gpu_str}{models}{issues}"
    )


def fix_instructions(ck: OllamaCheck) -> list[str]:
    """
    Return a list of human-readable fix instructions for all detected issues.
    Each string is one actionable step.
    """
    steps: list[str] = []
    for issue in ck.env_issues:
        if issue.severity == "error":
            prefix = "[FIX REQUIRED]"
        else:
            prefix = "[RECOMMENDED]"

        if platform.system() == "Windows":
            cmd = (
                f'[System.Environment]::SetEnvironmentVariable'
                f'("{issue.variable}", "{issue.recommended_value}", "User")'
            )
            shell = "PowerShell (Admin)"
        else:
            cmd = f'export {issue.variable}="{issue.recommended_value}"'
            shell = "Terminal (~/.bashrc or ~/.zshrc for persistence)"

        steps.append(
            f"{prefix} {issue.variable}: {issue.description}\n"
            f"  Run in {shell}:\n"
            f"  {cmd}"
        )
    return steps


# ---------------------------------------------------------------------------
#  Quick CLI for manual testing
#  python -m detect.ollama_check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    ck = check()
    print(summary(ck))
    print()
    fixes = fix_instructions(ck)
    if fixes:
        print("=== Issues detected ===")
        for f in fixes:
            print(f)
        print()
    print(json.dumps(ck.to_dict(), indent=2))
