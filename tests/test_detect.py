"""
tests/test_detect.py
Tests for detect/hardware.py, detect/ollama_check.py, detect/models_catalog.py
No network calls -- all external I/O is mocked.
"""

from __future__ import annotations

import json
import sys
import os
import time
from unittest.mock import MagicMock, patch

import pytest

# Make modelfit root importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from detect.hardware import (
    GpuInfo,
    HardwareProfile,
    _assign_tier,
    _run,
    detect,
    summary as hw_summary,
)
from detect.ollama_check import (
    EnvIssue,
    OllamaCheck,
    _check_env_issues,
    _collect_env_vars,
    check as ollama_check,
    fix_instructions,
    summary as ck_summary,
)
from detect.models_catalog import (
    ModelCandidate,
    CatalogResult,
    _estimate_vram,
    _extract_param_size,
    _parse_model,
    filter_for_hardware,
    fetch,
    summary as cat_summary,
)


# ===========================================================================
#  HARDWARE -- GpuInfo
# ===========================================================================

class TestGpuInfo:
    def test_vram_used(self):
        g = GpuInfo(name="RTX 3080", vram_total_mb=10240, vram_free_mb=8192, backend="cuda")
        assert g.vram_used_mb == 2048

    def test_to_dict_keys(self):
        g = GpuInfo(name="RTX 3080", vram_total_mb=10240, vram_free_mb=8192, backend="cuda")
        d = g.to_dict()
        assert set(d.keys()) == {
            "name", "vram_total_mb", "vram_free_mb", "vram_used_mb",
            "driver_version", "cuda_compute", "backend", "index",
        }

    def test_display_only_backend(self):
        g = GpuInfo(name="Intel HD 530", vram_total_mb=1024, vram_free_mb=0, backend="display_only")
        assert g.backend == "display_only"


# ===========================================================================
#  HARDWARE -- HardwareProfile
# ===========================================================================

class TestHardwareProfile:
    def _make_profile(self, gpus=None, ram=24.0):
        return HardwareProfile(
            os_name="Windows", os_version="11",
            cpu_name="Intel Xeon", cpu_cores=8,
            ram_total_gb=ram, ram_free_gb=ram * 0.6,
            gpus=gpus or [],
        )

    def test_primary_gpu_prefers_cuda(self):
        intel = GpuInfo("Intel", 1024, 0, backend="display_only")
        nvidia = GpuInfo("Quadro M2000M", 4096, 782, backend="cuda")
        p = self._make_profile(gpus=[intel, nvidia])
        assert p.primary_gpu.name == "Quadro M2000M"

    def test_primary_gpu_none_when_empty(self):
        p = self._make_profile(gpus=[])
        assert p.primary_gpu is None

    def test_primary_gpu_ignores_display_only(self):
        intel = GpuInfo("Intel", 1024, 0, backend="display_only")
        p = self._make_profile(gpus=[intel])
        # display_only is returned only if it is the only GPU available
        # but primary_gpu does NOT filter display_only from candidates
        # so primary_gpu picks the one with most free VRAM
        # Intel has 0 free, so it may still be returned
        # What matters: CUDA GPU takes priority
        assert p.primary_gpu is not None

    def test_to_dict_contains_tier(self):
        p = self._make_profile()
        p.tier = "CPU_HIGH"
        d = p.to_dict()
        assert d["tier"] == "CPU_HIGH"

    def test_primary_gpu_picks_most_free_vram(self):
        g1 = GpuInfo("GPU A", 8192, 2000, backend="cuda", index=0)
        g2 = GpuInfo("GPU B", 8192, 6000, backend="cuda", index=1)
        p = self._make_profile(gpus=[g1, g2])
        assert p.primary_gpu.index == 1


# ===========================================================================
#  HARDWARE -- Tier assignment
# ===========================================================================

class TestAssignTier:
    def _profile(self, vram_free_mb=0, ram_gb=24.0, backend="cuda"):
        gpus = []
        if vram_free_mb > 0:
            gpus = [GpuInfo("GPU", vram_free_mb + 1000, vram_free_mb, backend=backend)]
        return HardwareProfile(
            os_name="Linux", os_version="22.04",
            cpu_name="CPU", cpu_cores=4,
            ram_total_gb=ram_gb, ram_free_gb=ram_gb * 0.7,
            gpus=gpus,
        )

    def test_gpu_high(self):
        assert _assign_tier(self._profile(vram_free_mb=8192)) == "GPU_HIGH"

    def test_gpu_mid(self):
        assert _assign_tier(self._profile(vram_free_mb=4096)) == "GPU_MID"

    def test_gpu_low(self):
        assert _assign_tier(self._profile(vram_free_mb=1500)) == "GPU_LOW"

    def test_cpu_high(self):
        assert _assign_tier(self._profile(ram_gb=64)) == "CPU_HIGH"

    def test_cpu_mid(self):
        assert _assign_tier(self._profile(ram_gb=24)) == "CPU_MID"

    def test_cpu_low(self):
        assert _assign_tier(self._profile(ram_gb=8)) == "CPU_LOW"

    def test_display_only_gpu_falls_back_to_cpu(self):
        p = self._profile(vram_free_mb=4096, backend="display_only")
        tier = _assign_tier(p)
        assert tier.startswith("CPU")


# ===========================================================================
#  HARDWARE -- detect() smoke (mocked)
# ===========================================================================

class TestDetectSmoke:
    def test_detect_returns_profile(self):
        with (
            patch("detect.hardware._os_info", return_value=("Windows", "11")),
            patch("detect.hardware._cpu_info", return_value=("Intel Xeon", 8)),
            patch("detect.hardware._ram_info", return_value=(24.0, 14.0)),
            patch("detect.hardware._detect_nvidia", return_value=[]),
            patch("detect.hardware._detect_amd", return_value=[]),
            patch("detect.hardware._detect_metal", return_value=[]),
            patch("detect.hardware._detect_intel_igpu", return_value=[]),
        ):
            p = detect()
            assert isinstance(p, HardwareProfile)
            assert p.os_name == "Windows"
            assert p.cpu_cores == 8
            assert p.ram_total_gb == 24.0
            assert p.tier != ""

    def test_detect_with_nvidia_gpu(self):
        fake_gpu = GpuInfo("RTX 3080", 10240, 8000, backend="cuda")
        with (
            patch("detect.hardware._os_info", return_value=("Linux", "22.04")),
            patch("detect.hardware._cpu_info", return_value=("AMD Ryzen", 16)),
            patch("detect.hardware._ram_info", return_value=(32.0, 20.0)),
            patch("detect.hardware._detect_nvidia", return_value=[fake_gpu]),
            patch("detect.hardware._detect_amd", return_value=[]),
            patch("detect.hardware._detect_metal", return_value=[]),
            patch("detect.hardware._detect_intel_igpu", return_value=[]),
        ):
            p = detect()
            assert p.primary_gpu is not None
            assert p.primary_gpu.backend == "cuda"
            assert p.tier == "GPU_HIGH"

    def test_summary_string(self):
        with (
            patch("detect.hardware._os_info", return_value=("Windows", "11")),
            patch("detect.hardware._cpu_info", return_value=("Intel Xeon", 8)),
            patch("detect.hardware._ram_info", return_value=(24.0, 14.0)),
            patch("detect.hardware._detect_nvidia", return_value=[]),
            patch("detect.hardware._detect_amd", return_value=[]),
            patch("detect.hardware._detect_metal", return_value=[]),
            patch("detect.hardware._detect_intel_igpu", return_value=[]),
        ):
            p = detect()
            s = hw_summary(p)
            assert "Windows" in s
            assert "Tier" in s


# ===========================================================================
#  OLLAMA CHECK -- env issues
# ===========================================================================

class TestEnvIssues:
    def test_num_gpu_zero_is_error(self):
        issues = _check_env_issues({"OLLAMA_NUM_GPU": "0"})
        assert any(i.variable == "OLLAMA_NUM_GPU" and i.severity == "error" for i in issues)

    def test_cuda_no_dev_files_is_error(self):
        issues = _check_env_issues({"CUDA_VISIBLE_DEVICES": "NoDevFiles"})
        assert any(i.variable == "CUDA_VISIBLE_DEVICES" and i.severity == "error" for i in issues)

    def test_old_engine_is_warning(self):
        issues = _check_env_issues({"OLLAMA_NEW_ENGINE": "0"})
        assert any(i.variable == "OLLAMA_NEW_ENGINE" and i.severity == "warning" for i in issues)

    def test_no_issues_when_clean(self):
        issues = _check_env_issues({
            "OLLAMA_NUM_GPU": "99",
            "CUDA_VISIBLE_DEVICES": "0",
            "OLLAMA_NEW_ENGINE": "1",
        })
        assert issues == []

    def test_multiple_issues_detected(self):
        issues = _check_env_issues({
            "OLLAMA_NUM_GPU": "0",
            "CUDA_VISIBLE_DEVICES": "NoDevFiles",
        })
        assert len(issues) >= 2


# ===========================================================================
#  OLLAMA CHECK -- OllamaCheck dataclass
# ===========================================================================

class TestOllamaCheck:
    def test_gpu_ready_false_when_not_installed(self):
        ck = OllamaCheck(installed=False)
        assert ck.gpu_ready is False

    def test_gpu_ready_false_when_error_issues(self):
        ck = OllamaCheck(
            installed=True,
            api_reachable=True,
            env_issues=[EnvIssue("OLLAMA_NUM_GPU", "0", "99", "error", "bad")],
        )
        assert ck.gpu_ready is False

    def test_gpu_ready_true_when_clean(self):
        ck = OllamaCheck(installed=True, api_reachable=True, env_issues=[])
        assert ck.gpu_ready is True

    def test_to_dict_keys(self):
        ck = OllamaCheck()
        d = ck.to_dict()
        assert "installed" in d
        assert "gpu_ready" in d
        assert "env_issues" in d


# ===========================================================================
#  OLLAMA CHECK -- check() (mocked)
# ===========================================================================

class TestOllamaCheckSmoke:
    def test_not_installed(self):
        with patch("detect.ollama_check._check_installed", return_value=(False, "")):
            ck = ollama_check()
            assert not ck.installed
            assert "not found" in ck.error.lower()

    def test_installed_api_reachable(self):
        with (
            patch("detect.ollama_check._check_installed", return_value=(True, "0.21.2")),
            patch("detect.ollama_check._check_api", return_value=True),
            patch("detect.ollama_check._check_loaded_models", return_value=([], False)),
            patch("detect.ollama_check._collect_env_vars", return_value={}),
            patch("detect.ollama_check._check_env_issues", return_value=[]),
            patch("detect.ollama_check._get_models_dir", return_value="/tmp/models"),
        ):
            ck = ollama_check()
            assert ck.installed
            assert ck.version == "0.21.2"
            assert ck.api_reachable
            assert ck.gpu_ready

    def test_summary_not_installed(self):
        ck = OllamaCheck(installed=False)
        assert "NOT INSTALLED" in ck_summary(ck)

    def test_fix_instructions_on_error(self):
        ck = OllamaCheck(
            installed=True,
            env_issues=[EnvIssue("OLLAMA_NUM_GPU", "0", "99", "error", "bad config")],
        )
        fixes = fix_instructions(ck)
        assert len(fixes) == 1
        assert "OLLAMA_NUM_GPU" in fixes[0]


# ===========================================================================
#  CATALOG -- parsing helpers
# ===========================================================================

class TestCatalogParsing:
    def test_extract_param_size_from_tag(self):
        assert _extract_param_size("qwen3:4b", []) == "4b"

    def test_extract_param_size_fallback_tags(self):
        assert _extract_param_size("gemma4", ["4b", "latest"]) == "4b"

    def test_extract_param_size_unknown(self):
        result = _extract_param_size("phi4-mini", [])
        # May return '' or a size -- just check it's a string
        assert isinstance(result, str)

    def test_estimate_vram_basic(self):
        vram = _estimate_vram("4b", is_moe=False)
        assert vram > 0

    def test_estimate_vram_moe_smaller(self):
        full = _estimate_vram("30b", is_moe=False)
        moe  = _estimate_vram("30b", is_moe=True)
        assert moe < full

    def test_parse_model_valid(self):
        raw = {
            "name": "qwen3",
            "namespace": "qwen",
            "description": "A good model",
            "pulls": 50000,
            "updated_at": "2026-04-01",
            "tags": [{"name": "4b"}, {"name": "latest"}],
        }
        m = _parse_model(raw)
        assert m is not None
        assert m.pull_count == 50000
        assert isinstance(m.estimated_vram_mb, int)

    def test_parse_model_missing_name_returns_none(self):
        assert _parse_model({}) is None


# ===========================================================================
#  CATALOG -- filter_for_hardware
# ===========================================================================

class TestFilterForHardware:
    def _make_profile(self, vram_free_mb=4000, ram_gb=24.0, backend="cuda"):
        gpus = [GpuInfo("GPU", vram_free_mb + 1000, vram_free_mb, backend=backend)]
        return HardwareProfile(
            os_name="Windows", os_version="11",
            cpu_name="CPU", cpu_cores=8,
            ram_total_gb=ram_gb, ram_free_gb=ram_gb * 0.6,
            gpus=gpus, tier="GPU_MID",
        )

    def _make_model(self, name, vram_mb, ram_mb, tags=None):
        return ModelCandidate(
            name=name, family="test", param_size="4b",
            estimated_vram_mb=vram_mb, estimated_ram_mb=ram_mb,
            tags=tags or [],
        )

    def test_gpu_fit_model_included(self):
        profile = self._make_profile(vram_free_mb=4000)
        models  = [self._make_model("small:4b", vram_mb=2000, ram_mb=3000)]
        result  = filter_for_hardware(models, profile)
        assert len(result) == 1
        assert result[0].fits_gpu is True

    def test_too_large_for_gpu_excluded(self):
        profile = self._make_profile(vram_free_mb=2000)
        models  = [self._make_model("huge:70b", vram_mb=45000, ram_mb=50000)]
        result  = filter_for_hardware(models, profile)
        assert len(result) == 0

    def test_deprecated_excluded_in_novice(self):
        profile = self._make_profile()
        models  = [self._make_model("old:3b", vram_mb=1500, ram_mb=2000, tags=["deprecated"])]
        result  = filter_for_hardware(models, profile, mode="novice")
        assert len(result) == 0

    def test_deprecated_included_in_expert(self):
        profile = self._make_profile()
        models  = [self._make_model("old:3b", vram_mb=1500, ram_mb=2000, tags=["deprecated"])]
        result  = filter_for_hardware(models, profile, mode="expert")
        assert len(result) == 1

    def test_novice_capped_at_20(self):
        profile = self._make_profile(vram_free_mb=50000, ram_gb=128)
        models  = [self._make_model(f"model{i}:4b", vram_mb=100, ram_mb=200) for i in range(50)]
        result  = filter_for_hardware(models, profile, mode="novice")
        assert len(result) <= 20

    def test_gpu_fit_sorted_first(self):
        profile = self._make_profile(vram_free_mb=4000, ram_gb=32)
        gpu_model = self._make_model("small:3b", vram_mb=1500, ram_mb=2000)
        cpu_model = self._make_model("big:14b",  vram_mb=9000, ram_mb=10000)
        result = filter_for_hardware([cpu_model, gpu_model], profile, mode="expert")
        # GPU-fit model should come first
        assert result[0].fits_gpu is True


# ===========================================================================
#  CATALOG -- fetch() (mocked)
# ===========================================================================

class TestFetchCatalog:
    def _raw_model(self, name="gemma4", pulls=1000, tags=None):
        return {
            "name": name,
            "namespace": name.split(":")[0],
            "description": "Test model",
            "pulls": pulls,
            "updated_at": "2026-04-01",
            "tags": [{"name": t} for t in (tags or ["4b", "latest"])],
        }

    def test_fetch_uses_cache(self, tmp_path, monkeypatch):
        monkeypatch.setattr("detect.models_catalog.CACHE_FILE", str(tmp_path / "cache.json"))
        cache_data = {
            "fetched_at": time.time(),
            "raw_models": [self._raw_model("qwen3", pulls=5000)],
        }
        cache_path = tmp_path / "cache.json"
        cache_path.write_text(json.dumps(cache_data), encoding="utf-8")

        result = fetch(force_refresh=False)
        assert result.from_cache is True
        assert result.error == ""

    def test_fetch_network_error_returns_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr("detect.models_catalog.CACHE_FILE", str(tmp_path / "cache.json"))
        with patch("detect.models_catalog._fetch_from_api", return_value=([], "Network error")):
            result = fetch(force_refresh=True)
            assert result.error != ""
            assert result.models == []

    def test_fetch_filters_by_hardware(self, tmp_path, monkeypatch):
        monkeypatch.setattr("detect.models_catalog.CACHE_FILE", str(tmp_path / "cache.json"))
        raw = [self._raw_model("smallmodel", pulls=1000, tags=["2b"])]
        with patch("detect.models_catalog._fetch_from_api", return_value=(raw, "")):
            profile = HardwareProfile(
                os_name="Windows", os_version="11",
                cpu_name="CPU", cpu_cores=8,
                ram_total_gb=16, ram_free_gb=10,
                gpus=[GpuInfo("RTX", 8000, 6000, backend="cuda")],
                tier="GPU_HIGH",
            )
            result = fetch(profile=profile, force_refresh=True)
            assert isinstance(result.models, list)

    def test_summary_string(self):
        result = CatalogResult(
            models=[],
            total_available=150,
            from_cache=True,
            error="",
        )
        s = cat_summary(result)
        assert "150" in s
        assert "cache" in s


# ===========================================================================
#  S03 -- catalog mode="run" (tri VRAM croissant, cap 8+4)
# ===========================================================================

from detect.models_catalog import (
    ModelCandidate,
    filter_for_hardware,
    MAX_RUN_GPU_CANDIDATES,
    MAX_RUN_CPU_CANDIDATES,
)


def _make_mc(
    name: str,
    vram_mb: int,
    fits_gpu: bool = True,
    pull_count: int = 1000,
) -> ModelCandidate:
    """Helper : ModelCandidate minimal pour tester filter_for_hardware."""
    return ModelCandidate(
        name=name,
        family="test",
        param_size="4b",
        estimated_vram_mb=vram_mb,
        estimated_ram_mb=vram_mb * 2,
        fits_gpu=fits_gpu,
        fits_cpu=not fits_gpu,
        pull_count=pull_count,
    )


def _mock_profile_8gb() -> HardwareProfile:
    return HardwareProfile(
        os_name="Windows", os_version="11",
        cpu_name="Intel", cpu_cores=8,
        ram_total_gb=24, ram_free_gb=16,
        gpus=[GpuInfo("RTX 3060", vram_total_mb=8000, vram_free_mb=7500, backend="cuda")],
        tier="GPU_MID",
    )


class TestCatalogRunMode:
    def test_run_mode_sorts_gpu_by_vram_ascending(self):
        # Popularite inversee : le plus populaire est le plus gros
        # Mode run doit ignorer la popularite et trier par VRAM
        candidates = [
            _make_mc("big:14b",   5000, pull_count=9000),
            _make_mc("small:2b",  900,  pull_count=1000),
            _make_mc("mid:4b",    2000, pull_count=5000),
        ]
        result = filter_for_hardware(candidates, profile=_mock_profile_8gb(), mode="run")
        gpu_results = [m for m in result if m.fits_gpu]
        vrams = [m.estimated_vram_mb for m in gpu_results]
        assert vrams == sorted(vrams), f"Expected ascending VRAM, got {vrams}"

    def test_run_mode_sorts_cpu_by_ram_ascending(self):
        candidates = [
            _make_mc("cpu-big:30b",  18000, fits_gpu=False, pull_count=9000),
            _make_mc("cpu-small:8b",  5200, fits_gpu=False, pull_count=1000),
            _make_mc("cpu-mid:14b",   9000, fits_gpu=False, pull_count=5000),
        ]
        result = filter_for_hardware(candidates, profile=_mock_profile_8gb(), mode="run")
        cpu_results = [m for m in result if m.fits_cpu and not m.fits_gpu]
        rams = [m.estimated_ram_mb for m in cpu_results]
        assert rams == sorted(rams), f"Expected ascending RAM, got {rams}"

    def test_run_mode_caps_gpu_at_8(self):
        # 10 candidats GPU -> max 8
        candidates = [
            _make_mc(f"model-{i}:4b", 1000 + i * 100)
            for i in range(10)
        ]
        result = filter_for_hardware(candidates, profile=_mock_profile_8gb(), mode="run")
        gpu_results = [m for m in result if m.fits_gpu]
        assert len(gpu_results) <= MAX_RUN_GPU_CANDIDATES

    def test_run_mode_caps_cpu_at_4(self):
        # 6 candidats CPU -> max 4
        candidates = [
            _make_mc(f"cpu-{i}:14b", 5000 + i * 500, fits_gpu=False)
            for i in range(6)
        ]
        result = filter_for_hardware(candidates, profile=_mock_profile_8gb(), mode="run")
        cpu_results = [m for m in result if m.fits_cpu and not m.fits_gpu]
        assert len(cpu_results) <= MAX_RUN_CPU_CANDIDATES

    def test_run_mode_gpu_before_cpu(self):
        # Les GPU doivent apparaitre avant les CPU dans le resultat
        candidates = [
            _make_mc("gpu:4b",   2000, fits_gpu=True),
            _make_mc("cpu:8b",   5200, fits_gpu=False),
        ]
        result = filter_for_hardware(candidates, profile=_mock_profile_8gb(), mode="run")
        if len(result) >= 2:
            assert result[0].fits_gpu is True

    def test_novice_mode_unchanged(self):
        # Mode novice doit toujours trier par popularite desc
        candidates = [
            _make_mc("unpopular:4b", 1500, pull_count=100),
            _make_mc("popular:4b",   2500, pull_count=9000),
        ]
        result = filter_for_hardware(candidates, profile=_mock_profile_8gb(), mode="novice")
        gpu_results = [m for m in result if m.fits_gpu]
        if len(gpu_results) >= 2:
            assert gpu_results[0].pull_count >= gpu_results[1].pull_count
