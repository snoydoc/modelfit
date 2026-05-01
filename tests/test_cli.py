"""
tests/test_cli.py
Tests for cli.py -- argument parsing, helpers, command dispatch.
All I/O and submodule calls are mocked.
"""

from __future__ import annotations

import json
import os
import sys
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cli as C


# ===========================================================================
#  Helpers
# ===========================================================================

def _fake_profile():
    from detect.hardware import HardwareProfile, GpuInfo
    gpu = GpuInfo("Quadro M2000M", 4096, 782, backend="cuda", cuda_compute="5.0")
    p = HardwareProfile(
        os_name="Windows", os_version="11",
        cpu_name="Intel Xeon", cpu_cores=8,
        ram_total_gb=24.0, ram_free_gb=14.0,
        gpus=[gpu], tier="GPU_MID",
    )
    return p


def _fake_ck(installed=True, api_reachable=True):
    from detect.ollama_check import OllamaCheck
    return OllamaCheck(
        installed=installed,
        version="0.21.2",
        api_reachable=api_reachable,
        env_issues=[],
    )


def _fake_session():
    from benchmark.runner import BenchmarkSession, ModelResult, RunResult
    session = BenchmarkSession(
        started_at="2026-04-26T00:30:00",
        finished_at="2026-04-26T01:00:00",
    )
    mr = ModelResult(model="gemma4:e2b", tier="GPU")
    mr.tok_s_avg = 38.4
    mr.tok_s_std = 1.2
    mr.ttft_avg_ms = 420.0
    mr.vram_avg_mb = 1580.0
    mr.ram_avg_mb = 1240.0
    mr.error_count = 0
    r = RunResult("gemma4:e2b", "code_01", "code", 1)
    r.tok_s = 38.4
    r.tokens_out = 200
    mr.runs = [r]
    session.models.append(mr)
    return session


def _fake_profile_result():
    from recommender.profiles import ProfileResult, Recommendation, ScoredModel
    sm = ScoredModel(
        model="gemma4:e2b", tier="GPU",
        tok_s_avg=38.4, tok_s_std=1.2,
        ttft_avg_ms=420.0, vram_avg_mb=1580.0,
        ram_avg_mb=1240.0, error_count=0,
        score_final=0.95, speed_label="fast",
        speed_description="GPU, comfortable for chat",
    )
    recs = {
        "FAST":    Recommendation("FAST",    "gemma4:e2b",  tok_s=38.4, score=0.95, reason="Best overall"),
        "QUALITY": Recommendation("QUALITY", "qwen3:30b-a3b", tok_s=2.1, score=0.60, reason="Largest usable"),
        "CODING":  Recommendation("CODING",  "gemma4:e2b",  tok_s=38.4, score=0.90, reason="Best on code"),
    }
    return ProfileResult(
        hardware_tier="GPU_MID",
        scored_models=[sm],
        recommendations=recs,
    )


# ===========================================================================
#  Argument parser
# ===========================================================================

class TestParser:
    def _parse(self, *args):
        return C.build_parser().parse_args(list(args))

    def test_novice_command(self):
        args = self._parse("novice")
        assert args.command == "novice"

    def test_expert_command(self):
        args = self._parse("expert")
        assert args.command == "expert"

    def test_single_requires_model(self):
        with pytest.raises(SystemExit):
            self._parse("single")

    def test_single_with_model(self):
        args = self._parse("single", "--model", "qwen3:4b")
        assert args.model == "qwen3:4b"

    def test_single_defaults(self):
        args = self._parse("single", "--model", "qwen3:4b")
        assert args.preset == "quick"
        assert args.runs == 3

    def test_single_custom_preset_and_runs(self):
        args = self._parse("single", "--model", "qwen3:4b", "--preset", "coding", "--runs", "5")
        assert args.preset == "coding"
        assert args.runs == 5

    def test_report_command(self):
        args = self._parse("report", "--last")
        assert args.command == "report"

    def test_contribute_command(self):
        args = self._parse("contribute")
        assert args.command == "contribute"

    def test_no_command_exits(self):
        # main() prints help and calls sys.exit(0) when no command given
        with patch("sys.argv", ["modelfit"]):  # no subcommand
            with pytest.raises(SystemExit) as exc:
                C.main()
            assert exc.value.code == 0

    def test_version_flag(self):
        with pytest.raises(SystemExit) as exc:
            self._parse("--version")
        assert exc.value.code == 0


# ===========================================================================
#  _bar helper (from installer -- sanity check via import)
# ===========================================================================

class TestCLIHelpers:
    def test_sep_prints(self, capsys):
        C._sep()
        out = capsys.readouterr().out
        assert "=" in out

    def test_header_prints_title(self, capsys):
        C._header("TEST TITLE")
        out = capsys.readouterr().out
        assert "TEST TITLE" in out

    def test_save_result_creates_file(self, tmp_path):
        with patch.object(C, "RESULTS_LOCAL", str(tmp_path)):
            path = C._save_result({"models": []}, {"os_name": "Windows"}, {})
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert data["hardware"]["os_name"] == "Windows"

    def test_load_last_result_empty(self, tmp_path):
        with patch.object(C, "RESULTS_LOCAL", str(tmp_path)):
            result = C._load_last_result()
        assert result is None

    def test_load_last_result_finds_file(self, tmp_path):
        test_data = {"saved_at": "20260426_010000", "session": {}}
        p = tmp_path / "session_20260426_010000.json"
        p.write_text(json.dumps(test_data), encoding="utf-8")
        with patch.object(C, "RESULTS_LOCAL", str(tmp_path)):
            result = C._load_last_result()
        assert result is not None
        assert result["saved_at"] == "20260426_010000"

    def test_load_last_result_picks_most_recent(self, tmp_path):
        data = {
            "session_20260425_000000.json": {"saved_at": "20260425_000000"},
            "session_20260426_000000.json": {"saved_at": "20260426_000000"},
        }
        for name, content in data.items():
            (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
        with patch.object(C, "RESULTS_LOCAL", str(tmp_path)):
            result = C._load_last_result()
        assert "20260426" in result["saved_at"]


# ===========================================================================
#  _check_ollama_or_exit
# ===========================================================================

class TestCheckOllamaOrExit:
    def test_exits_if_not_installed(self):
        ck = _fake_ck(installed=False)
        with pytest.raises(SystemExit):
            C._check_ollama_or_exit(lambda _: [], ck)

    def test_exits_if_api_unreachable(self):
        ck = _fake_ck(api_reachable=False)
        with pytest.raises(SystemExit):
            C._check_ollama_or_exit(lambda _: [], ck)

    def test_passes_when_all_ok(self, capsys):
        ck = _fake_ck()
        C._check_ollama_or_exit(lambda _: [], ck)   # should not raise

    def test_prints_warnings_for_env_issues(self, capsys):
        from detect.ollama_check import EnvIssue
        ck = _fake_ck()
        issue = EnvIssue("OLLAMA_NUM_GPU", "0", "99", "warning", "old setting")
        C._check_ollama_or_exit(lambda _: [str(issue)], ck)
        out = capsys.readouterr().out
        assert "WARNING" in out


# ===========================================================================
#  cmd_single -- fully mocked
# ===========================================================================

class TestCmdSingle:
    def _run_single(self, model="gemma4:e2b", preset="quick", runs=1):
        args = MagicMock()
        args.model  = model
        args.preset = preset
        args.runs   = runs

        profile = _fake_profile()
        ck      = _fake_ck()
        session = _fake_session()
        session.models[0].compute_stats()

        with (
            patch.object(C, "_import_detect", return_value=(
                lambda: profile,
                lambda p: "summary",
                lambda: ck,
                lambda c: "ck_summary",
                lambda c: [],
                MagicMock(), MagicMock(),
            )),
            patch.object(C, "_import_benchmark", return_value=(
                MagicMock(),
                lambda cfg: session,
                lambda s: [{"model": "gemma4:e2b", "tier": "GPU",
                             "tok_s_avg": 38.4, "ttft_ms": 420.0,
                             "vram_mb": 1580.0, "errors": 0}],
                lambda p: [],
                [],
            )),
            patch.object(C, "_import_recommender", return_value=(
                MagicMock(), MagicMock(), {}, MagicMock(return_value=True), MagicMock(return_value=(True, ""))
            )),
            patch.object(C, "_save_result", return_value="/tmp/fake.json"),
        ):
            C.cmd_single(args)

    def test_runs_without_error(self, capsys):
        self._run_single()
        out = capsys.readouterr().out
        assert "gemma4:e2b" in out

    def test_shows_tok_s(self, capsys):
        self._run_single()
        out = capsys.readouterr().out
        assert "38.4" in out


# ===========================================================================
#  cmd_report
# ===========================================================================

class TestCmdReport:
    def test_no_results(self, tmp_path, capsys):
        with patch.object(C, "RESULTS_LOCAL", str(tmp_path)):
            args = MagicMock()
            C.cmd_report(args)
        out = capsys.readouterr().out
        assert "No saved sessions" in out

    def test_shows_recommendations(self, tmp_path, capsys):
        data = {
            "saved_at": "20260426_010000",
            "hardware": {
                "os_name": "Windows", "os_version": "11",
                "ram_total_gb": 24, "tier": "GPU_MID",
                "primary_gpu": {"name": "Quadro M2000M"},
            },
            "recommendations": {
                "FAST": {"model": "gemma4:e2b", "tok_s": 38.4, "reason": "best"},
            },
            "session": {
                "models": [{
                    "model": "gemma4:e2b", "skipped": False,
                    "tok_s_avg": 38.4, "vram_avg_mb": 1580,
                    "error_count": 0,
                }],
            },
        }
        p = tmp_path / "session_20260426_010000.json"
        p.write_text(json.dumps(data), encoding="utf-8")

        with patch.object(C, "RESULTS_LOCAL", str(tmp_path)):
            args = MagicMock()
            C.cmd_report(args)

        out = capsys.readouterr().out
        assert "gemma4:e2b" in out
        assert "FAST" in out
        assert "38.4" in out


# ===========================================================================
#  cmd_contribute
# ===========================================================================

class TestCmdContribute:
    def test_no_results(self, tmp_path, capsys):
        with patch.object(C, "RESULTS_LOCAL", str(tmp_path)):
            C.cmd_contribute(MagicMock())
        out = capsys.readouterr().out
        assert "No saved sessions" in out

    def test_creates_community_profile(self, tmp_path, capsys):
        data = {
            "saved_at": "20260426_010000",
            "hardware": {
                "os_name": "Windows", "os_version": "11",
                "ram_total_gb": 24, "tier": "GPU_MID",
                "cpu_name": "Intel Xeon",
                "primary_gpu": {
                    "name": "Quadro M2000M",
                    "vram_total_mb": 4096,
                    "vram_free_mb": 782,
                    "backend": "cuda",
                },
            },
            "recommendations": {
                "FAST": {"model": "gemma4:e2b"},
            },
            "session": {
                "ollama_version": "0.21.2",
                "models": [{
                    "model": "gemma4:e2b", "skipped": False,
                    "tok_s_avg": 38.4, "ttft_avg_ms": 420,
                    "ram_avg_mb": 1240, "vram_avg_mb": 1580,
                    "error_count": 0,
                }],
            },
        }
        p = tmp_path / "session_20260426_010000.json"
        p.write_text(json.dumps(data), encoding="utf-8")

        community_dir = tmp_path / "community"

        with (
            patch.object(C, "RESULTS_LOCAL", str(tmp_path)),
            patch("cli.os.path.dirname", return_value=str(tmp_path)),
        ):
            C.cmd_contribute(MagicMock())

        out = capsys.readouterr().out
        assert "CONTRIBUTE" in out or "Profile saved" in out or "HOW TO CONTRIBUTE" in out


# ===========================================================================
#  S05 -- cmd_run() tests d'integration
# ===========================================================================

from recommender.profiles import ProfileResult, ScoredModel
from detect.models_catalog import ModelCandidate


def _make_args_run(
    target="balanced", auto_pull=False, dry_run=False, full_bench=False
):
    return MagicMock(
        target=target,
        auto_pull=auto_pull,
        dry_run=dry_run,
        full_bench=full_bench,
    )


def _make_catalog_candidate(name: str, vram_mb: int, fits_gpu: bool = True):
    return ModelCandidate(
        name=name, family="test", param_size="4b",
        estimated_vram_mb=vram_mb, estimated_ram_mb=vram_mb * 2,
        fits_gpu=fits_gpu, fits_cpu=not fits_gpu,
    )


def _make_profile_result_run(
    tok_s: float, score_final: float, model: str = "test:4b"
) -> ProfileResult:
    sm = ScoredModel(
        model=model, tier="GPU_MID",
        tok_s_avg=tok_s, tok_s_std=0.1,
        ttft_avg_ms=200, vram_avg_mb=2000, ram_avg_mb=0,
        error_count=0, score_final=score_final,
        speed_label="fast", speed_description="GPU, comfortable for chat",
    )
    return ProfileResult(
        hardware_tier="GPU_MID",
        scored_models=[sm],
        recommendations={},
    )


def _base_patches(catalog_models, score_return):
    """Patches communs a tous les tests cmd_run."""
    fake_ck = MagicMock(installed=True, api_reachable=True, issues=[])
    return [
        patch("cli._import_detect", return_value=(
            MagicMock(return_value=_fake_profile()),  # hw_detect
            MagicMock(return_value="GPU_MID / 24GB RAM / Quadro M2000M"),  # hw_summary
            MagicMock(return_value=fake_ck),  # ollama_check
            MagicMock(return_value="Ollama OK"),  # ck_summary
            MagicMock(return_value=[]),  # fix_instructions
            MagicMock(return_value=MagicMock(models=catalog_models)),  # catalog_fetch
            MagicMock(return_value="Catalog OK"),  # cat_summary
        )),
        patch("cli._import_benchmark", return_value=(
            MagicMock(),  # RunnerConfig
            MagicMock(return_value=MagicMock()),  # bench_run
            MagicMock(),  # quick_rank
            MagicMock(return_value=[MagicMock()]),  # get_preset
            [],  # ALL_PROMPTS
        )),
        patch("cli._import_recommender", return_value=(
            MagicMock(return_value=score_return),  # rec_score
            MagicMock(),  # install_recommended
            {"fast": {"min_tok_s": 8.0, "min_score": 0.60},
             "balanced": {"min_tok_s": 3.0, "min_score": 0.45},
             "quality": {"min_tok_s": 1.5, "min_score": 0.30}},  # TARGET_THRESHOLDS
            MagicMock(return_value=True),  # is_installed_locally
            MagicMock(return_value=(True, "")),  # pull_fn
        )),
        patch("cli._check_ollama_or_exit"),
        patch("cli._save_result"),
    ]


class TestCmdRun:
    def test_dry_run_no_inference(self, capsys):
        """--dry-run affiche le plan sans lancer bench_run."""
        candidates = [_make_catalog_candidate("gemma4:e2b", 1580)]
        result_ok  = _make_profile_result_run(tok_s=10.0, score_final=0.80)
        mock_bench = MagicMock(return_value=MagicMock())

        patches = _base_patches(candidates, result_ok)
        # On remplace bench_run par un mock tracable
        with patches[0], patches[1] as p_bench, patches[2], patches[3], patches[4]:
            # Surcharger bench_run dans le tuple
            bench_tuple = list(p_bench.return_value)
            bench_tuple[1] = mock_bench
            p_bench.return_value = tuple(bench_tuple)
            C.cmd_run(_make_args_run(dry_run=True))

        out = capsys.readouterr().out
        assert "DRY RUN" in out

    def test_stops_at_first_model_meeting_threshold(self, capsys):
        """La boucle s'arrete au premier modele qui passe le seuil."""
        candidates = [
            _make_catalog_candidate("gemma4:e2b", 1580),
            _make_catalog_candidate("qwen3:4b",   2865),
        ]
        result_ok = _make_profile_result_run(tok_s=10.0, score_final=0.80, model="gemma4:e2b")
        patches = _base_patches(candidates, result_ok)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            C.cmd_run(_make_args_run(target="balanced"))
        out = capsys.readouterr().out
        assert "Target 'balanced' met" in out

    def test_no_candidates_exits_with_code_1(self):
        """Catalogue vide -> sys.exit(1)."""
        patches = _base_patches([], _make_profile_result_run(1.0, 0.1))
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            with pytest.raises(SystemExit) as exc:
                C.cmd_run(_make_args_run())
        assert exc.value.code == 1

    def test_no_winner_shows_warning(self, capsys):
        """Aucun modele ne passe le seuil -> WARNING + meilleur quand meme."""
        candidates = [_make_catalog_candidate("gemma3:4b", 3300)]
        result_ko  = _make_profile_result_run(tok_s=1.0, score_final=0.10, model="gemma3:4b")
        patches = _base_patches(candidates, result_ko)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            C.cmd_run(_make_args_run(target="fast"))
        out = capsys.readouterr().out
        assert "WARNING" in out or "No model met" in out

    def test_fast_target_rejects_moderate_speed(self, capsys):
        """Target fast rejette un modele a 5 tok/s (< 8.0)."""
        candidates = [_make_catalog_candidate("qwen3:4b", 2865)]
        result_moderate = _make_profile_result_run(tok_s=5.0, score_final=0.55)
        patches = _base_patches(candidates, result_moderate)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            C.cmd_run(_make_args_run(target="fast"))
        out = capsys.readouterr().out
        assert "Target 'fast' met" not in out

    def test_quality_target_accepts_slow_model(self, capsys):
        """Target quality accepte 2.0 tok/s (>= 1.5) si score OK."""
        candidates = [_make_catalog_candidate("qwen3:8b", 5200, fits_gpu=False)]
        result_slow_ok = _make_profile_result_run(tok_s=2.0, score_final=0.35, model="qwen3:8b")
        patches = _base_patches(candidates, result_slow_ok)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            C.cmd_run(_make_args_run(target="quality"))
        out = capsys.readouterr().out
        assert "Target 'quality' met" in out

    def test_parser_run_command_exists(self):
        """Le parser reconnait la commande 'run'."""
        parser = C.build_parser()
        args = parser.parse_args(["run", "--target", "fast", "--dry-run"])
        assert args.command == "run"
        assert args.target == "fast"
        assert args.dry_run is True
        assert args.auto_pull is False

    def test_parser_run_default_target_balanced(self):
        """--target defaut est 'balanced'."""
        parser = C.build_parser()
        args = parser.parse_args(["run"])
        assert args.target == "balanced"
