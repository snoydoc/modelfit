"""
detect/hardware.py
Detects GPU, VRAM, RAM, CPU, OS.
Pure stdlib -- zero external dependencies.
Supports Windows, Linux, macOS (best-effort).
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
#  Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GpuInfo:
    name: str
    vram_total_mb: int
    vram_free_mb: int
    driver_version: str = ""
    cuda_compute: str = ""       # e.g. "5.0"
    backend: str = "unknown"     # "cuda" | "rocm" | "metal" | "cpu"
    index: int = 0

    @property
    def vram_used_mb(self) -> int:
        return self.vram_total_mb - self.vram_free_mb

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "vram_total_mb": self.vram_total_mb,
            "vram_free_mb": self.vram_free_mb,
            "vram_used_mb": self.vram_used_mb,
            "driver_version": self.driver_version,
            "cuda_compute": self.cuda_compute,
            "backend": self.backend,
            "index": self.index,
        }


@dataclass
class HardwareProfile:
    os_name: str                        # "Windows" | "Linux" | "Darwin"
    os_version: str                     # "11" | "22.04" | "14.4"
    cpu_name: str
    cpu_cores: int
    ram_total_gb: float
    ram_free_gb: float
    gpus: list[GpuInfo] = field(default_factory=list)
    tier: str = "unknown"               # assigned by _assign_tier()

    @property
    def primary_gpu(self) -> Optional[GpuInfo]:
        """Best GPU for inference (most free VRAM, CUDA preferred)."""
        cuda = [g for g in self.gpus if g.backend == "cuda"]
        if cuda:
            return max(cuda, key=lambda g: g.vram_free_mb)
        if self.gpus:
            return max(self.gpus, key=lambda g: g.vram_free_mb)
        return None

    def to_dict(self) -> dict:
        return {
            "os_name": self.os_name,
            "os_version": self.os_version,
            "cpu_name": self.cpu_name,
            "cpu_cores": self.cpu_cores,
            "ram_total_gb": self.ram_total_gb,
            "ram_free_gb": self.ram_free_gb,
            "gpus": [g.to_dict() for g in self.gpus],
            "primary_gpu": self.primary_gpu.to_dict() if self.primary_gpu else None,
            "tier": self.tier,
        }


# ---------------------------------------------------------------------------
#  Tier assignment
#  Called after detection to produce a human-readable tier label.
# ---------------------------------------------------------------------------

TIER_RULES = [
    # (min_vram_free_mb, tier_label)
    (6 * 1024, "GPU_HIGH"),
    (3 * 1024, "GPU_MID"),
    (1 * 1024, "GPU_LOW"),
]

RAM_TIER_RULES = [
    (32, "CPU_HIGH"),
    (16, "CPU_MID"),
    (0,  "CPU_LOW"),
]


def _assign_tier(profile: HardwareProfile) -> str:
    gpu = profile.primary_gpu
    if gpu and gpu.backend in ("cuda", "rocm", "metal"):
        free = gpu.vram_free_mb
        for min_mb, label in TIER_RULES:
            if free >= min_mb:
                return label
        return "GPU_LOW"

    ram = profile.ram_total_gb
    for min_ram, label in RAM_TIER_RULES:
        if ram >= min_ram:
            return label
    return "CPU_LOW"


# ---------------------------------------------------------------------------
#  OS helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], timeout: int = 8) -> str:
    """Run a subprocess and return stdout. Returns '' on any error."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="replace",
        )
        return result.stdout.strip()
    except Exception:
        return ""


def _os_info() -> tuple[str, str]:
    """Return (os_name, os_version)."""
    system = platform.system()
    if system == "Windows":
        ver = platform.version()          # e.g. "10.0.22631"
        # Map build number to friendly name
        build = ver.split(".")[-1] if "." in ver else ""
        try:
            b = int(build)
            if b >= 22000:
                friendly = "11"
            else:
                friendly = "10"
        except ValueError:
            friendly = ver
        return "Windows", friendly
    if system == "Linux":
        try:
            with open("/etc/os-release") as f:
                txt = f.read()
            m = re.search(r'VERSION_ID="?([^"\n]+)"?', txt)
            return "Linux", m.group(1) if m else platform.release()
        except Exception:
            return "Linux", platform.release()
    if system == "Darwin":
        return "Darwin", platform.mac_ver()[0]
    return system, platform.release()


def _cpu_info() -> tuple[str, int]:
    """Return (cpu_name, physical_cores)."""
    system = platform.system()
    cores = os.cpu_count() or 1
    name = platform.processor() or "Unknown CPU"

    if system == "Windows":
        out = _run(["wmic", "cpu", "get", "Name", "/value"])
        for line in out.splitlines():
            if line.startswith("Name="):
                name = line.split("=", 1)[1].strip()
                break
        out2 = _run(["wmic", "cpu", "get", "NumberOfCores", "/value"])
        for line in out2.splitlines():
            if line.startswith("NumberOfCores="):
                try:
                    cores = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
                break

    elif system == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                txt = f.read()
            m = re.search(r"model name\s*:\s*(.+)", txt)
            if m:
                name = m.group(1).strip()
            physical = len(set(re.findall(r"physical id\s*:\s*(\d+)", txt)))
            cores_per = len(set(re.findall(r"core id\s*:\s*(\d+)", txt)))
            if physical and cores_per:
                cores = physical * cores_per
        except Exception:
            pass

    elif system == "Darwin":
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            name = out
        out2 = _run(["sysctl", "-n", "hw.physicalcpu"])
        try:
            cores = int(out2)
        except ValueError:
            pass

    return name.strip(), cores


def _ram_info() -> tuple[float, float]:
    """Return (total_gb, free_gb) rounded to 1 decimal."""
    system = platform.system()

    if system == "Windows":
        total_raw = _run(["wmic", "OS", "get", "TotalVisibleMemorySize", "/value"])
        free_raw  = _run(["wmic", "OS", "get", "FreePhysicalMemory",     "/value"])
        total_kb, free_kb = 0, 0
        for line in total_raw.splitlines():
            if line.startswith("TotalVisibleMemorySize="):
                try:
                    total_kb = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
        for line in free_raw.splitlines():
            if line.startswith("FreePhysicalMemory="):
                try:
                    free_kb = int(line.split("=", 1)[1].strip())
                except ValueError:
                    pass
        return round(total_kb / 1024 / 1024, 1), round(free_kb / 1024 / 1024, 1)

    if system == "Linux":
        try:
            with open("/proc/meminfo") as f:
                txt = f.read()
            total_m = re.search(r"MemTotal:\s+(\d+)", txt)
            avail_m = re.search(r"MemAvailable:\s+(\d+)", txt)
            total_kb = int(total_m.group(1)) if total_m else 0
            free_kb  = int(avail_m.group(1)) if avail_m else 0
            return round(total_kb / 1024 / 1024, 1), round(free_kb / 1024 / 1024, 1)
        except Exception:
            return 0.0, 0.0

    if system == "Darwin":
        total_raw = _run(["sysctl", "-n", "hw.memsize"])
        try:
            total_bytes = int(total_raw)
            total_gb = round(total_bytes / 1024 ** 3, 1)
        except ValueError:
            total_gb = 0.0
        # vm_stat for free pages
        vm = _run(["vm_stat"])
        page_size = 4096
        free_pages = 0
        m = re.search(r"Pages free:\s+(\d+)", vm)
        if m:
            free_pages = int(m.group(1))
        free_gb = round(free_pages * page_size / 1024 ** 3, 1)
        return total_gb, free_gb

    return 0.0, 0.0


# ---------------------------------------------------------------------------
#  GPU detection -- Nvidia (nvidia-smi)
# ---------------------------------------------------------------------------

def _detect_nvidia() -> list[GpuInfo]:
    """Detect Nvidia GPUs via nvidia-smi. Returns [] if not found."""
    # Try common paths first, then PATH
    candidates = [
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        "nvidia-smi",
    ]
    nsmi = None
    for c in candidates:
        out = _run([c, "--version"], timeout=4)
        if out:
            nsmi = c
            break
    if not nsmi:
        return []

    query = (
        "index,name,memory.total,memory.free,"
        "driver_model.current,compute_cap"
    )
    raw = _run([
        nsmi,
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ])
    if not raw:
        return []

    driver_raw = _run([nsmi, "--query-gpu=driver_version", "--format=csv,noheader"])
    drivers = [d.strip() for d in driver_raw.splitlines() if d.strip()]

    gpus: list[GpuInfo] = []
    for i, line in enumerate(raw.splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx          = int(parts[0])
            name         = parts[1]
            vram_total   = int(float(parts[2]))
            vram_free    = int(float(parts[3]))
            # parts[4] = driver model (WDDM / TCC / [N/A])
            compute      = parts[5]
            driver_ver   = drivers[i] if i < len(drivers) else ""
        except (ValueError, IndexError):
            continue

        gpus.append(GpuInfo(
            name=name,
            vram_total_mb=vram_total,
            vram_free_mb=vram_free,
            driver_version=driver_ver,
            cuda_compute=compute,
            backend="cuda",
            index=idx,
        ))
    return gpus


# ---------------------------------------------------------------------------
#  GPU detection -- AMD (rocm-smi)
# ---------------------------------------------------------------------------

def _detect_amd() -> list[GpuInfo]:
    """Detect AMD GPUs via rocm-smi. Returns [] if not found."""
    raw = _run(["rocm-smi", "--showmeminfo", "vram", "--csv"])
    if not raw:
        return []
    gpus: list[GpuInfo] = []
    for i, line in enumerate(raw.splitlines()[1:]):   # skip header
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            vram_total_bytes = int(parts[1])
            vram_used_bytes  = int(parts[2])
            total_mb = vram_total_bytes // (1024 * 1024)
            used_mb  = vram_used_bytes  // (1024 * 1024)
            free_mb  = total_mb - used_mb
        except (ValueError, IndexError):
            continue

        name_raw = _run(["rocm-smi", "--showproductname", "--csv"])
        name = f"AMD GPU {i}"
        for nl in name_raw.splitlines()[1:]:
            np = nl.split(",")
            if len(np) >= 2:
                name = np[1].strip()
                break

        gpus.append(GpuInfo(
            name=name,
            vram_total_mb=total_mb,
            vram_free_mb=free_mb,
            backend="rocm",
            index=i,
        ))
    return gpus


# ---------------------------------------------------------------------------
#  GPU detection -- Apple Metal (macOS)
# ---------------------------------------------------------------------------

def _detect_metal() -> list[GpuInfo]:
    """Detect Apple Metal GPU (unified memory). Returns [] if not macOS."""
    if platform.system() != "Darwin":
        return []

    raw = _run(["system_profiler", "SPDisplaysDataType"])
    if not raw:
        return []

    name = "Apple GPU"
    m = re.search(r"Chipset Model:\s+(.+)", raw)
    if m:
        name = m.group(1).strip()

    # Unified memory: read total from sysctl, use 70% as VRAM estimate
    mem_raw = _run(["sysctl", "-n", "hw.memsize"])
    try:
        total_bytes = int(mem_raw)
        vram_total = int(total_bytes * 0.70 / (1024 * 1024))
        vram_free  = int(total_bytes * 0.50 / (1024 * 1024))   # rough estimate
    except ValueError:
        vram_total, vram_free = 0, 0

    return [GpuInfo(
        name=name,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        backend="metal",
        index=0,
    )]


# ---------------------------------------------------------------------------
#  GPU detection -- Intel iGPU (Windows WMI, informational only)
#  Note: Ollama does NOT use Intel iGPU for inference.
#        We detect it to EXCLUDE it from the inference candidates.
# ---------------------------------------------------------------------------

def _detect_intel_igpu() -> list[GpuInfo]:
    """Detect Intel iGPU via WMI (Windows only). Marked backend='display_only'."""
    if platform.system() != "Windows":
        return []

    raw = _run([
        "wmic", "path", "Win32_VideoController",
        "where", "Name like '%Intel%'",
        "get", "Name,AdapterRAM",
        "/format:csv",
    ])
    if not raw:
        return []

    gpus: list[GpuInfo] = []
    for i, line in enumerate(raw.splitlines()):
        parts = [p.strip() for p in line.split(",")]
        # CSV: Node,AdapterRAM,Name
        if len(parts) < 3 or parts[0] == "Node":
            continue
        try:
            vram_bytes = int(parts[1])
            vram_mb    = vram_bytes // (1024 * 1024)
        except (ValueError, IndexError):
            vram_mb = 0
        name = parts[2] if len(parts) > 2 else "Intel iGPU"
        gpus.append(GpuInfo(
            name=name,
            vram_total_mb=vram_mb,
            vram_free_mb=0,
            backend="display_only",   # NOT used by Ollama
            index=i,
        ))
    return gpus


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def detect() -> HardwareProfile:
    """
    Run full hardware detection and return a HardwareProfile.

    Detection order:
      1. Nvidia CUDA  (nvidia-smi)
      2. AMD ROCm     (rocm-smi)
      3. Apple Metal  (system_profiler, macOS only)
      4. Intel iGPU   (wmic, Windows only, informational)

    The tier is assigned automatically from the detected hardware.
    """
    os_name, os_version = _os_info()
    cpu_name, cpu_cores = _cpu_info()
    ram_total, ram_free = _ram_info()

    gpus: list[GpuInfo] = []

    nvidia = _detect_nvidia()
    if nvidia:
        gpus.extend(nvidia)

    if not nvidia:
        amd = _detect_amd()
        gpus.extend(amd)

    if platform.system() == "Darwin":
        metal = _detect_metal()
        gpus.extend(metal)

    # Always collect Intel iGPU info on Windows (for documentation, not inference)
    if platform.system() == "Windows":
        intel = _detect_intel_igpu()
        gpus.extend(intel)

    profile = HardwareProfile(
        os_name=os_name,
        os_version=os_version,
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total,
        ram_free_gb=ram_free,
        gpus=gpus,
    )
    profile.tier = _assign_tier(profile)
    return profile


def summary(profile: HardwareProfile) -> str:
    """Return a one-line human-readable summary of the hardware."""
    gpu = profile.primary_gpu
    if gpu and gpu.backend not in ("display_only",):
        gpu_str = f"{gpu.name} ({gpu.vram_free_mb} MB VRAM free, {gpu.backend.upper()})"
    else:
        gpu_str = "No inference GPU detected"

    return (
        f"{profile.os_name} {profile.os_version} | "
        f"{profile.cpu_name} ({profile.cpu_cores} cores) | "
        f"RAM {profile.ram_free_gb}/{profile.ram_total_gb} GB free | "
        f"{gpu_str} | "
        f"Tier: {profile.tier}"
    )


# ---------------------------------------------------------------------------
#  Quick CLI for manual testing
#  python -m detect.hardware
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    p = detect()
    print(summary(p))
    print()
    print(json.dumps(p.to_dict(), indent=2))
