"""
detect/models_catalog.py
Fetches the list of available models from ollama.com/library.
Filters candidates based on the detected hardware profile.
Cache: ~/.modelfit/catalog_cache.json (TTL 24h).
Pure stdlib -- zero external dependencies.
"""

from __future__ import annotations

import json
import os
import platform
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

from detect.hardware import HardwareProfile


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

OLLAMA_SEARCH_API = "https://ollama.com/api/models"
CACHE_TTL_SECONDS = 24 * 3600          # 24 hours
MAX_NOVICE_CANDIDATES = 20             # cap for NOVICE mode
MAX_RUN_GPU_CANDIDATES = 8             # cap GPU tier for RUN mode
MAX_RUN_CPU_CANDIDATES = 4             # cap CPU tier for RUN mode
MODELFIT_DIR = os.path.join(os.path.expanduser("~"), ".modelfit")
CACHE_FILE = os.path.join(MODELFIT_DIR, "catalog_cache.json")

# Approximate VRAM/RAM required per model size (in MB).
# Used for pre-filtering before the benchmark.
# These are ESTIMATES -- the real benchmark validates them.
SIZE_ESTIMATES_MB = {
    "1b":  900,
    "2b":  1_500,
    "3b":  2_000,
    "4b":  2_700,
    "6b":  4_000,
    "7b":  4_500,
    "8b":  5_200,
    "9b":  6_000,
    "11b": 7_500,
    "12b": 8_000,
    "13b": 9_000,
    "14b": 9_300,
    "22b": 14_000,
    "30b": 18_000,
    "32b": 20_000,
    "34b": 22_000,
    "70b": 45_000,
    "72b": 47_000,
}

# Families known to use MoE (Mixture of Experts) -- actual VRAM << param count
MOE_FAMILIES = {"qwen3-moe", "qwen3", "mixtral", "deepseek-moe"}

# Tags to exclude from NOVICE mode
EXCLUDED_TAGS_NOVICE = {"deprecated", "experimental", "unsafe"}


# ---------------------------------------------------------------------------
#  Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ModelCandidate:
    name: str                           # e.g. "qwen3:4b"
    family: str                         # e.g. "qwen3"
    param_size: str                     # e.g. "4b"
    estimated_vram_mb: int              # estimated VRAM needed
    estimated_ram_mb: int               # estimated RAM needed (if CPU mode)
    tags: list[str] = field(default_factory=list)
    description: str = ""
    pull_count: int = 0                 # popularity signal
    updated_at: str = ""
    is_moe: bool = False
    fits_gpu: bool = False              # set by filter_for_hardware()
    fits_cpu: bool = False              # set by filter_for_hardware()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "param_size": self.param_size,
            "estimated_vram_mb": self.estimated_vram_mb,
            "estimated_ram_mb": self.estimated_ram_mb,
            "tags": self.tags,
            "description": self.description,
            "pull_count": self.pull_count,
            "updated_at": self.updated_at,
            "is_moe": self.is_moe,
            "fits_gpu": self.fits_gpu,
            "fits_cpu": self.fits_cpu,
        }


@dataclass
class CatalogResult:
    models: list[ModelCandidate] = field(default_factory=list)
    fetched_at: float = 0.0             # unix timestamp
    from_cache: bool = False
    error: str = ""
    total_available: int = 0

    def to_dict(self) -> dict:
        return {
            "models": [m.to_dict() for m in self.models],
            "fetched_at": self.fetched_at,
            "from_cache": self.from_cache,
            "error": self.error,
            "total_available": self.total_available,
        }


# ---------------------------------------------------------------------------
#  Cache helpers
# ---------------------------------------------------------------------------

def _ensure_modelfit_dir() -> None:
    os.makedirs(MODELFIT_DIR, exist_ok=True)


def _load_cache() -> Optional[dict]:
    """Return cached catalog if it exists and is not expired. Else None."""
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        fetched_at = data.get("fetched_at", 0)
        if time.time() - fetched_at < CACHE_TTL_SECONDS:
            return data
    except Exception:
        pass
    return None


def _save_cache(data: dict) -> None:
    _ensure_modelfit_dir()
    try:
        tmp = CACHE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, CACHE_FILE)
    except Exception:
        pass


# ---------------------------------------------------------------------------
#  Fetch from Ollama API
# ---------------------------------------------------------------------------

def _fetch_from_api(limit: int = 200) -> tuple[list[dict], str]:
    """
    Fetch model list from ollama.com/api/models.
    Returns (raw_models_list, error_string).
    The API returns JSON with a 'models' key.
    """
    url = f"{OLLAMA_SEARCH_API}?q=&limit={limit}&sort=featured"
    try:
        req = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "modelfit/1.0 (https://github.com/modelfit)",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body)
            return data.get("models", []), ""
    except urllib.error.HTTPError as e:
        return [], f"HTTP {e.code}: {e.reason}"
    except urllib.error.URLError as e:
        return [], f"Network error: {e.reason}"
    except json.JSONDecodeError as e:
        return [], f"JSON parse error: {e}"
    except Exception as e:
        return [], str(e)


# ---------------------------------------------------------------------------
#  Parse raw API response into ModelCandidate
# ---------------------------------------------------------------------------

def _extract_param_size(name: str, tags: list[str]) -> str:
    """
    Extract parameter size string (e.g. '4b', '7b') from model name or tags.
    Returns '' if not found.
    """
    import re
    # Try name first: qwen3:4b, gemma4:e4b, phi4-mini, llama3.2:3b
    m = re.search(r":([0-9]+\.?[0-9]*[bBmMkK])", name)
    if m:
        return m.group(1).lower()
    # Try from tags
    for tag in tags:
        m = re.search(r"([0-9]+\.?[0-9]*[bBmMkK])", tag)
        if m:
            return m.group(1).lower()
    return ""


def _estimate_vram(param_size: str, is_moe: bool) -> int:
    """
    Return estimated VRAM in MB.
    MoE models use far less VRAM per token than their param count suggests.
    """
    key = param_size.lower().rstrip("b") + "b" if param_size else ""
    base = SIZE_ESTIMATES_MB.get(key, 0)
    if not base:
        # Try to parse the number and interpolate
        import re
        m = re.match(r"([0-9]+\.?[0-9]*)", param_size)
        if m:
            val = float(m.group(1))
            base = int(val * 700)   # rough: 700 MB per B param (Q4)
    if is_moe:
        # MoE: only ~20% of params are active per token
        base = int(base * 0.20)
    return base


def _parse_model(raw: dict) -> Optional[ModelCandidate]:
    """Parse a raw API model dict into a ModelCandidate."""
    name = raw.get("name", "")
    if not name:
        return None

    family = raw.get("namespace", name.split(":")[0].split("-")[0])
    tags = [t.get("name", "") for t in raw.get("tags", []) if isinstance(t, dict)]
    description = raw.get("description", "")
    pull_count = raw.get("pulls", 0) or 0
    updated_at = raw.get("updated_at", "")

    # Latest tag as canonical name
    canonical = f"{name}:latest" if ":" not in name else name

    param_size = _extract_param_size(canonical, tags)
    is_moe = any(f in family.lower() for f in MOE_FAMILIES)
    is_moe = is_moe or "moe" in canonical.lower() or "a3b" in canonical.lower()

    estimated_vram = _estimate_vram(param_size, is_moe)
    # For CPU mode, we add OS + process overhead
    estimated_ram = int(estimated_vram * 1.15) if estimated_vram else 0

    return ModelCandidate(
        name=canonical,
        family=family,
        param_size=param_size,
        estimated_vram_mb=estimated_vram,
        estimated_ram_mb=estimated_ram,
        tags=tags,
        description=description,
        pull_count=pull_count,
        updated_at=updated_at,
        is_moe=is_moe,
    )


# ---------------------------------------------------------------------------
#  Hardware filtering
# ---------------------------------------------------------------------------

def filter_for_hardware(
    models: list[ModelCandidate],
    profile: HardwareProfile,
    mode: str = "novice",               # "novice" | "expert"
) -> list[ModelCandidate]:
    """
    Mark each model as fits_gpu / fits_cpu based on the hardware profile.
    In NOVICE mode, also exclude deprecated/experimental models and cap at 20.
    Returns the filtered and sorted list.
    """
    gpu = profile.primary_gpu

    # Available VRAM for inference (leave 10% headroom)
    vram_available = int(gpu.vram_free_mb * 0.90) if gpu and gpu.backend not in ("display_only",) else 0
    # Available RAM for CPU inference (leave 30% for OS + Ollama overhead)
    ram_available  = int(profile.ram_total_gb * 1024 * 0.70)

    result: list[ModelCandidate] = []

    for m in models:
        # Novice: skip excluded tags
        if mode == "novice":
            if any(t in EXCLUDED_TAGS_NOVICE for t in m.tags):
                continue

        # GPU fit: estimated VRAM <= available
        if vram_available > 0 and m.estimated_vram_mb > 0:
            m.fits_gpu = m.estimated_vram_mb <= vram_available

        # CPU fit: estimated RAM <= available
        if m.estimated_ram_mb > 0:
            m.fits_cpu = m.estimated_ram_mb <= ram_available

        # Keep if fits at least one mode
        if m.fits_gpu or m.fits_cpu:
            result.append(m)

    # Sort: GPU-fit first, then by pull count (popularity) desc
    result.sort(key=lambda m: (not m.fits_gpu, -m.pull_count))

    if mode == "novice":
        result = result[:MAX_NOVICE_CANDIDATES]

    if mode == "run":
        # Séparer GPU et CPU
        gpu_candidates = [m for m in result if m.fits_gpu]
        cpu_candidates = [m for m in result if m.fits_cpu and not m.fits_gpu]

        # Trier par VRAM/RAM croissante : commence par le plus léger
        # Raison : moins de risque OOM, plus rapide à bencher,
        # la boucle adaptative s'arrête dès qu'un modèle suffit
        gpu_candidates.sort(key=lambda m: m.estimated_vram_mb)
        cpu_candidates.sort(key=lambda m: m.estimated_ram_mb)

        result = gpu_candidates[:MAX_RUN_GPU_CANDIDATES] + \
                 cpu_candidates[:MAX_RUN_CPU_CANDIDATES]

    return result


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def fetch(
    profile: Optional[HardwareProfile] = None,
    mode: str = "novice",
    force_refresh: bool = False,
    verbose: bool = False,
) -> CatalogResult:
    """
    Fetch the Ollama model catalog.

    Args:
        profile:       HardwareProfile from detect.hardware.detect()
                       If provided, models are filtered for compatibility.
        mode:          "novice" (filtered, max 20) or "expert" (all compatible)
        force_refresh: Ignore cache and fetch fresh data
        verbose:       Print progress to stdout

    Returns:
        CatalogResult with .models list ready for use.
    """
    result = CatalogResult(fetched_at=time.time())

    # Try cache first
    if not force_refresh:
        cached = _load_cache()
        if cached:
            if verbose:
                print("  [catalog] Loaded from cache (< 24h old)")
            raw_models = cached.get("raw_models", [])
            result.from_cache = True
            result.fetched_at = cached.get("fetched_at", time.time())
        else:
            raw_models = None
    else:
        raw_models = None

    # Fetch from network if needed
    if raw_models is None:
        if verbose:
            print("  [catalog] Fetching from ollama.com/library...")
        raw_models, err = _fetch_from_api()
        if err:
            result.error = err
            if verbose:
                print(f"  [catalog] Error: {err}")
            # Return empty on network failure -- do not crash
            return result
        # Save to cache
        _save_cache({"fetched_at": time.time(), "raw_models": raw_models})
        if verbose:
            print(f"  [catalog] Fetched {len(raw_models)} models from API")

    result.total_available = len(raw_models)

    # Parse all models
    parsed: list[ModelCandidate] = []
    for raw in raw_models:
        m = _parse_model(raw)
        if m:
            parsed.append(m)

    # Filter for hardware if profile provided
    if profile:
        parsed = filter_for_hardware(parsed, profile, mode=mode)
        if verbose:
            gpu_fit = sum(1 for m in parsed if m.fits_gpu)
            cpu_fit = sum(1 for m in parsed if m.fits_cpu and not m.fits_gpu)
            print(f"  [catalog] After hardware filter: {gpu_fit} GPU-fit, {cpu_fit} CPU-only")

    result.models = parsed
    return result


def summary(result: CatalogResult) -> str:
    """One-line summary of the catalog result."""
    src = "cache" if result.from_cache else "ollama.com"
    if result.error:
        return f"Catalog: ERROR ({result.error})"
    gpu_fit = sum(1 for m in result.models if m.fits_gpu)
    total   = len(result.models)
    return (
        f"Catalog ({src}): {result.total_available} total models | "
        f"{total} compatible | {gpu_fit} GPU-fit"
    )


# ---------------------------------------------------------------------------
#  Quick CLI
#  python -m detect.models_catalog
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from detect.hardware import detect as hw_detect

    verbose = "--verbose" in sys.argv or "-v" in sys.argv
    force   = "--refresh" in sys.argv or "-r" in sys.argv

    print("Detecting hardware...")
    profile = hw_detect()
    print(f"Tier: {profile.tier}")
    print()

    print("Fetching model catalog...")
    result = fetch(profile=profile, mode="novice", force_refresh=force, verbose=verbose)
    print(summary(result))
    print()

    for m in result.models[:10]:
        gpu_tag = "[GPU]" if m.fits_gpu else "[CPU]"
        moe_tag = " [MoE]" if m.is_moe else ""
        print(f"  {gpu_tag}{moe_tag} {m.name:<45} ~{m.estimated_vram_mb:>5} MB VRAM")
    if len(result.models) > 10:
        print(f"  ... and {len(result.models) - 10} more")
