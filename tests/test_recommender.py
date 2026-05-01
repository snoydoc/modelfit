"""
tests/test_recommender.py
Tests for recommender/profiles.py and recommender/installer.py.
All external I/O is mocked.
"""

from __future__ import annotations

import sys
import os
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.runner import BenchmarkSession, ModelResult, RunResult
from detect.hardware import HardwareProfile, GpuInfo
from recommender.profiles import (
    ScoredModel,
    Recommendation,
    ProfileResult,
    _normalise,
    _speed_label,
    _category_tok_s,
    score,
    MIN_TOK_S_USABLE,
)
from recommender.installer import (
    _bar,
    _human_size,
    _is_installed,
    is_installed_locally,
    pull,
    pull_many,
    install_recommended,
)


# ===========================================================================
#  Helpers
# ===========================================================================

def _make_run(prompt_id: str, category: str, tok_s: float, error: str = "") -> RunResult:
    r = RunResult("m", prompt_id, category, 1)
    r.tok_s = tok_s
    r.error = error
    r.load_ms = 200
    r.prompt_ms = 100
    r.vram_after_mb = 1500
    r.ram_after_mb = 3000
    return r


def _make_model_result(
    model: str,
    tok_s_avg: float,
    tok_s_std: float = 0.5,
    ttft: float = 500.0,
    skipped: bool = False,
    runs: list[RunResult] | None = None,
) -> ModelResult:
    mr = ModelResult(model=model, skipped=skipped)
    mr.tok_s_avg   = tok_s_avg
    mr.tok_s_std   = tok_s_std
    mr.ttft_avg_ms = ttft
    mr.vram_avg_mb = 1500
    mr.ram_avg_mb  = 3000
    mr.error_count = 0
    if runs:
        mr.runs = runs
    return mr


def _make_session(*model_specs) -> BenchmarkSession:
    """model_specs: (name, tok_s_avg) tuples."""
    session = BenchmarkSession()
    for name, tok_s in model_specs:
        runs = [
            _make_run("code_01", "code",      tok_s * 1.0),
            _make_run("debug_01", "debug",     tok_s * 0.9),
            _make_run("reasoning_01", "reasoning", tok_s * 0.8),
            _make_run("chat_01", "chat",       tok_s * 1.1),
        ]
        mr = _make_model_result(name, tok_s, runs=runs)
        session.models.append(mr)
    return session


# ===========================================================================
#  _normalise
# ===========================================================================

class TestNormalise:
    def test_basic(self):
        result = _normalise([0.0, 5.0, 10.0])
        assert result == [0.0, 0.5, 1.0]

    def test_all_equal(self):
        result = _normalise([7.0, 7.0, 7.0])
        assert result == [1.0, 1.0, 1.0]

    def test_inverted(self):
        result = _normalise([0.0, 10.0], higher_is_better=False)
        assert result[0] == 1.0
        assert result[1] == 0.0

    def test_single_value(self):
        result = _normalise([42.0])
        assert result == [1.0]

    def test_empty(self):
        assert _normalise([]) == []


# ===========================================================================
#  _speed_label
# ===========================================================================

class TestSpeedLabel:
    def test_blazing(self):
        label, _ = _speed_label(50.0)
        assert label == "blazing"

    def test_fast(self):
        label, _ = _speed_label(25.0)
        assert label == "fast"

    def test_moderate(self):
        label, _ = _speed_label(12.0)
        assert label == "moderate"

    def test_slow(self):
        label, _ = _speed_label(4.0)
        assert label == "slow"

    def test_very_slow(self):
        label, _ = _speed_label(0.5)
        assert label == "very slow"

    def test_returns_tuple(self):
        result = _speed_label(20.0)
        assert isinstance(result, tuple)
        assert len(result) == 2


# ===========================================================================
#  _category_tok_s
# ===========================================================================

class TestCategoryTokS:
    def test_code_category(self):
        mr = ModelResult(model="m")
        mr.runs = [
            _make_run("code_01", "code",  10.0),
            _make_run("debug_01", "debug", 8.0),
            _make_run("chat_01", "chat",  20.0),
        ]
        result = _category_tok_s(mr, {"code", "debug"})
        assert result == pytest.approx(9.0)

    def test_excludes_errors(self):
        mr = ModelResult(model="m")
        mr.runs = [
            _make_run("code_01", "code", 10.0),
            _make_run("code_02", "code",  0.0, error="HTTP 500"),
        ]
        result = _category_tok_s(mr, {"code"})
        assert result == 10.0

    def test_empty_runs(self):
        mr = ModelResult(model="m")
        assert _category_tok_s(mr, {"code"}) == 0.0

    def test_no_matching_category(self):
        mr = ModelResult(model="m")
        mr.runs = [_make_run("chat_01", "chat", 15.0)]
        assert _category_tok_s(mr, {"code"}) == 0.0


# ===========================================================================
#  score() -- main recommender
# ===========================================================================

class TestScore:
    def test_empty_session(self):
        result = score(BenchmarkSession())
        assert result.scored_models == []
        for rec in result.recommendations.values():
            assert rec.model is None

    def test_skipped_models_excluded(self):
        session = BenchmarkSession()
        session.models.append(_make_model_result("skip:4b", 15.0, skipped=True))
        result = score(session)
        assert result.scored_models == []

    def test_below_min_tok_s_excluded(self):
        session = BenchmarkSession()
        session.models.append(_make_model_result("slow:4b", MIN_TOK_S_USABLE * 0.1))
        result = score(session)
        assert result.scored_models == []

    def test_fast_is_highest_score(self):
        session = _make_session(
            ("fast:4b",  40.0),
            ("slow:14b",  2.0),
        )
        result = score(session)
        assert result.recommendations["FAST"].model == "fast:4b"

    def test_quality_picks_largest_usable(self):
        session = _make_session(
            ("fast:4b",   40.0),
            ("large:14b",  2.0),
        )
        result = score(session)
        # QUALITY should prefer larger (slower) model
        assert result.recommendations["QUALITY"].model == "large:14b"

    def test_coding_uses_code_debug_score(self):
        session = BenchmarkSession()
        # Model A : great at code, mediocre overall
        runs_a = [
            _make_run("code_01", "code",  50.0),
            _make_run("debug_01", "debug", 45.0),
            _make_run("chat_01", "chat",   5.0),
        ]
        mr_a = _make_model_result("coder:4b", 30.0, runs=runs_a)
        # Model B : fast overall but weak at code
        runs_b = [
            _make_run("code_01", "code",  10.0),
            _make_run("debug_01", "debug", 10.0),
            _make_run("chat_01", "chat",   40.0),
        ]
        mr_b = _make_model_result("general:4b", 30.0, runs=runs_b)
        session.models = [mr_a, mr_b]
        result = score(session)
        assert result.recommendations["CODING"].model == "coder:4b"

    def test_scored_models_sorted_by_score(self):
        session = _make_session(
            ("a:4b", 5.0),
            ("b:4b", 40.0),
            ("c:4b", 15.0),
        )
        result = score(session)
        scores = [m.score_final for m in result.scored_models]
        assert scores == sorted(scores, reverse=True)

    def test_single_model(self):
        session = _make_session(("only:4b", 20.0))
        result = score(session)
        assert result.scored_models[0].model == "only:4b"
        # All three recommendations should point to the same model
        models = {r.model for r in result.recommendations.values() if r.model}
        assert "only:4b" in models

    def test_score_final_between_0_and_1(self):
        session = _make_session(("a:4b", 10.0), ("b:4b", 40.0))
        result = score(session)
        for sm in result.scored_models:
            assert 0.0 <= sm.score_final <= 1.0

    def test_hardware_tier_passed_through(self):
        profile = HardwareProfile(
            os_name="Windows", os_version="11",
            cpu_name="Intel", cpu_cores=8,
            ram_total_gb=24, ram_free_gb=14,
            tier="GPU_MID",
        )
        result = score(BenchmarkSession(), profile=profile)
        assert result.hardware_tier == "GPU_MID"

    def test_recommendation_has_alternatives(self):
        session = _make_session(
            ("a:4b", 40.0), ("b:4b", 20.0), ("c:4b", 10.0),
        )
        result = score(session)
        fast_rec = result.recommendations["FAST"]
        assert isinstance(fast_rec.alternatives, list)

    def test_to_dict(self):
        session = _make_session(("m:4b", 15.0))
        result = score(session)
        d = result.to_dict()
        assert "hardware_tier" in d
        assert "scored_models" in d
        assert "recommendations" in d

    def test_summary_string(self):
        session = _make_session(("m:4b", 15.0))
        result = score(session)
        s = result.summary()
        assert "FAST" in s
        assert "QUALITY" in s
        assert "CODING" in s


# ===========================================================================
#  installer -- _bar and _human_size
# ===========================================================================

class TestInstallerHelpers:
    def test_bar_full(self):
        bar = _bar(100, 100)
        assert "100.0%" in bar

    def test_bar_half(self):
        bar = _bar(50, 100)
        assert "50.0%" in bar

    def test_bar_zero(self):
        bar = _bar(0, 100)
        assert "0.0%" in bar

    def test_bar_unknown(self):
        bar = _bar(0, 0)
        assert "?" in bar

    def test_human_size_bytes(self):
        assert "500.0 B" in _human_size(500)

    def test_human_size_mb(self):
        result = _human_size(5 * 1024 * 1024)
        assert "5.0 MB" in result

    def test_human_size_gb(self):
        result = _human_size(3 * 1024 ** 3)
        assert "3.0 GB" in result


# ===========================================================================
#  _is_installed
# ===========================================================================

class TestIsInstalled:
    def _mock_api(self, installed_names: list[str]):
        import json
        data = json.dumps({"models": [{"name": n} for n in installed_names]})
        mock_resp = MagicMock()
        mock_resp.read.return_value = data.encode()
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        return mock_resp

    def test_model_present(self):
        with patch("urllib.request.urlopen", return_value=self._mock_api(["qwen3:4b"])):
            assert _is_installed("qwen3:4b") is True

    def test_model_absent(self):
        with patch("urllib.request.urlopen", return_value=self._mock_api(["gemma4:e2b"])):
            assert _is_installed("qwen3:4b") is False

    def test_api_failure_falls_back(self):
        with patch("urllib.request.urlopen", side_effect=Exception("conn refused")):
            with patch("subprocess.run") as mock_run:
                mock_run.return_value = MagicMock(stdout="qwen3:4b   ...\n")
                assert _is_installed("qwen3:4b") is True


# ===========================================================================
#  pull()
# ===========================================================================

class TestPull:
    def test_skip_if_already_installed(self):
        with patch("recommender.installer._is_installed", return_value=True):
            ok, msg = pull("qwen3:4b", ask_confirmation=False)
        assert ok is True
        assert msg == "already_installed"

    def test_cancelled_by_user(self):
        with (
            patch("recommender.installer._is_installed", return_value=False),
            patch("recommender.installer.confirm_pull", return_value=False),
        ):
            ok, msg = pull("qwen3:4b", ask_confirmation=True)
        assert ok is False
        assert msg == "cancelled_by_user"

    def test_successful_pull(self):
        with (
            patch("recommender.installer._is_installed", return_value=False),
            patch("recommender.installer._pull_subprocess", return_value=(True, "")),
        ):
            ok, msg = pull("qwen3:4b", ask_confirmation=False)
        assert ok is True

    def test_failed_pull(self):
        with (
            patch("recommender.installer._is_installed", return_value=False),
            patch("recommender.installer._pull_subprocess", return_value=(False, "network error")),
        ):
            ok, msg = pull("qwen3:4b", ask_confirmation=False, quiet=True)
        assert ok is False
        assert "network error" in msg


# ===========================================================================
#  pull_many()
# ===========================================================================

class TestPullMany:
    def test_pulls_all_models(self):
        with (
            patch("recommender.installer._is_installed", return_value=False),
            patch("recommender.installer._pull_subprocess", return_value=(True, "")),
        ):
            results = pull_many(
                ["a:4b", "b:4b"],
                ask_confirmation=False,
                quiet=True,
            )
        assert len(results) == 2
        assert all(ok for ok, _ in results.values())

    def test_partial_failure(self):
        def fake_pull_sub(model, **kwargs):
            return (True, "") if model == "good:4b" else (False, "err")

        with (
            patch("recommender.installer._is_installed", return_value=False),
            patch("recommender.installer._pull_subprocess", side_effect=lambda m, **kw: (True, "") if m == "good:4b" else (False, "err")),
        ):
            results = pull_many(
                ["good:4b", "bad:4b"],
                ask_confirmation=False,
                quiet=True,
            )
        assert results["good:4b"][0] is True
        assert results["bad:4b"][0] is False


# ===========================================================================
#  S01 -- meets_target() + best_model()
# ===========================================================================

from recommender.profiles import TARGET_THRESHOLDS


def _make_profile_result_mt(tok_s: float, score_final: float, model: str = "test:4b") -> ProfileResult:
    """Helper : ProfileResult minimal pour tester meets_target."""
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


class TestBestModel:
    def test_returns_first_scored_model(self):
        result = _make_profile_result_mt(10.0, 0.80)
        assert result.best_model() is not None
        assert result.best_model().model == "test:4b"

    def test_returns_none_when_empty(self):
        result = ProfileResult(hardware_tier="GPU_MID", scored_models=[], recommendations={})
        assert result.best_model() is None


class TestMeetsTarget:
    # -- balanced (min_tok_s=3.0, min_score=0.45) --
    def test_balanced_above_both_thresholds(self):
        result = _make_profile_result_mt(tok_s=5.0, score_final=0.60)
        assert result.meets_target("balanced") is True

    def test_balanced_below_tok_s(self):
        result = _make_profile_result_mt(tok_s=2.0, score_final=0.60)
        assert result.meets_target("balanced") is False

    def test_balanced_below_score(self):
        result = _make_profile_result_mt(tok_s=5.0, score_final=0.30)
        assert result.meets_target("balanced") is False

    def test_balanced_exactly_at_threshold(self):
        # Exactement sur le seuil -> True (>= pas >)
        t = TARGET_THRESHOLDS["balanced"]
        result = _make_profile_result_mt(tok_s=t["min_tok_s"], score_final=t["min_score"])
        assert result.meets_target("balanced") is True

    # -- fast (min_tok_s=8.0, min_score=0.60) --
    def test_fast_accepts_high_speed(self):
        result = _make_profile_result_mt(tok_s=10.0, score_final=0.75)
        assert result.meets_target("fast") is True

    def test_fast_rejects_moderate_speed(self):
        result = _make_profile_result_mt(tok_s=5.0, score_final=0.75)
        assert result.meets_target("fast") is False

    # -- quality (min_tok_s=1.5, min_score=0.30) --
    def test_quality_accepts_slow_model(self):
        result = _make_profile_result_mt(tok_s=2.0, score_final=0.35)
        assert result.meets_target("quality") is True

    # -- edge cases --
    def test_no_candidates_returns_false(self):
        result = ProfileResult(hardware_tier="GPU_MID", scored_models=[], recommendations={})
        assert result.meets_target("balanced") is False

    def test_unknown_target_falls_back_to_balanced(self):
        # Un target inconnu doit se comporter comme "balanced"
        result_ok = _make_profile_result_mt(tok_s=5.0, score_final=0.60)
        result_ko = _make_profile_result_mt(tok_s=2.0, score_final=0.60)
        assert result_ok.meets_target("nonexistent") is True
        assert result_ko.meets_target("nonexistent") is False


# ===========================================================================
#  S02 -- is_installed_locally()
# ===========================================================================

OLLAMA_LIST_OUTPUT = """NAME                    ID              SIZE    MODIFIED
qwen3:4b                abc123          2.5 GB  2 hours ago
gemma4:e2b              def456          1.6 GB  3 days ago
"""


class TestIsInstalledLocally:
    def _mock_run(self, stdout: str = OLLAMA_LIST_OUTPUT, returncode: int = 0):
        mock = MagicMock()
        mock.returncode = returncode
        mock.stdout = stdout
        return mock

    def test_model_found_with_tag(self):
        with patch("subprocess.run", return_value=self._mock_run()):
            assert is_installed_locally("qwen3:4b") is True

    def test_model_not_found(self):
        with patch("subprocess.run", return_value=self._mock_run()):
            assert is_installed_locally("phi4:latest") is False

    def test_model_without_tag_matches_latest(self):
        # "qwen3" -> cherche "qwen3:latest" -- pas dans la liste -> False
        # On ajoute qwen3:latest dans la liste pour tester le match
        output = OLLAMA_LIST_OUTPUT + "qwen3:latest            ghi789          4.7 GB  1 day ago\n"
        with patch("subprocess.run", return_value=self._mock_run(stdout=output)):
            assert is_installed_locally("qwen3") is True

    def test_model_name_case_insensitive(self):
        with patch("subprocess.run", return_value=self._mock_run()):
            assert is_installed_locally("QWEN3:4b") is True

    def test_ollama_list_nonzero_returncode_returns_false(self):
        with patch("subprocess.run", return_value=self._mock_run(returncode=1)):
            assert is_installed_locally("qwen3:4b") is False

    def test_subprocess_exception_returns_false(self):
        with patch("subprocess.run", side_effect=Exception("not found")):
            assert is_installed_locally("qwen3:4b") is False


# ===========================================================================
#  install_recommended()
# ===========================================================================

class TestInstallRecommended:
    def test_deduplicates_same_model(self):
        recs = {
            "FAST":   {"model": "gemma4:e2b"},
            "CODING": {"model": "gemma4:e2b"},
            "QUALITY":{"model": "qwen3:30b"},
        }
        pulled = []
        def fake_pull(model, **kw):
            pulled.append(model)
            return True, ""

        with patch("recommender.installer.pull", side_effect=fake_pull):
            install_recommended(recs, quiet=True)

        # gemma4:e2b should only appear once
        assert pulled.count("gemma4:e2b") == 1
        assert "qwen3:30b" in pulled

    def test_empty_recommendations(self):
        results = install_recommended({}, quiet=True)
        assert results == {}
