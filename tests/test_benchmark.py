"""
tests/test_benchmark.py
Tests for benchmark/prompts.py and benchmark/runner.py.
All Ollama API calls are mocked -- no real server needed.
"""

from __future__ import annotations

import json
import sys
import os
import time
from unittest.mock import MagicMock, patch, call

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.prompts import (
    ALL_PROMPTS,
    CATEGORIES,
    PRESET_QUICK,
    PRESET_CODING,
    Prompt,
    get_prompt,
    get_by_category,
    get_preset,
)
from benchmark.runner import (
    RunResult,
    ModelResult,
    BenchmarkSession,
    RunnerConfig,
    _calc_tok_s,
    _gpu_snap,
    _detect_family,
    _is_reasoning_model,
    get_adaptive_timeout,
    get_token_multiplier,
    _save_response,
    run,
    quick_rank,
    RAM_FREE_MIN_MB,
    GPU_TEMP_CRIT_C,
    TOKEN_MULTIPLIERS,
)


# ===========================================================================
#  PROMPTS
# ===========================================================================

class TestPromptCatalog:
    def test_total_count(self):
        assert len(ALL_PROMPTS) == 18

    def test_six_categories(self):
        cats = {p.category for p in ALL_PROMPTS}
        assert cats == set(CATEGORIES)

    def test_three_per_category(self):
        for cat in CATEGORIES:
            assert len(get_by_category(cat)) == 3, f"{cat} should have 3 prompts"

    def test_all_ids_unique(self):
        ids = [p.id for p in ALL_PROMPTS]
        assert len(ids) == len(set(ids))

    def test_all_prompts_have_text(self):
        for p in ALL_PROMPTS:
            assert len(p.text) > 50, f"{p.id} text too short"

    def test_all_prompts_have_min_tokens(self):
        for p in ALL_PROMPTS:
            assert p.expected_min_tokens > 0

    def test_get_prompt_found(self):
        p = get_prompt("code_01")
        assert p is not None
        assert p.category == "code"

    def test_get_prompt_not_found(self):
        assert get_prompt("nonexistent") is None

    def test_get_by_category_code(self):
        prompts = get_by_category("code")
        assert len(prompts) == 3
        assert all(p.category == "code" for p in prompts)

    def test_get_by_category_unknown(self):
        assert get_by_category("unknown") == []

    def test_preset_quick(self):
        prompts = get_preset("quick")
        assert len(prompts) == len(PRESET_QUICK)

    def test_preset_coding(self):
        prompts = get_preset("coding")
        assert len(prompts) == len(PRESET_CODING)
        assert all(p.category in ("code", "debug") for p in prompts)

    def test_preset_full(self):
        prompts = get_preset("full")
        assert len(prompts) == 18

    def test_preset_by_category(self):
        prompts = get_preset("reasoning")
        assert len(prompts) == 3
        assert all(p.category == "reasoning" for p in prompts)

    def test_preset_unknown_returns_empty(self):
        assert get_preset("blablabla") == []

    def test_prompt_to_dict(self):
        p = get_prompt("debug_01")
        d = p.to_dict()
        assert set(d.keys()) == {"id", "category", "title", "text",
                                  "expected_min_tokens", "language"}


# ===========================================================================
#  RunResult
# ===========================================================================

class TestRunResult:
    def _make(self, **kwargs):
        defaults = dict(
            model="test:4b", prompt_id="code_01",
            prompt_category="code", run_index=1,
        )
        defaults.update(kwargs)
        return RunResult(**defaults)

    def test_ram_delta(self):
        r = self._make(ram_before_mb=1000.0, ram_after_mb=1500.0)
        assert r.ram_delta_mb == 500.0

    def test_vram_delta(self):
        r = self._make(vram_before_mb=500, vram_after_mb=700)
        assert r.vram_delta_mb == 200

    def test_to_dict_keys(self):
        r = self._make()
        d = r.to_dict()
        assert "tok_s" in d
        assert "response_ok" in d
        assert "error" in d

    def test_response_ok_false_by_default(self):
        r = self._make()
        assert r.response_ok is False


# ===========================================================================
#  ModelResult
# ===========================================================================

class TestModelResult:
    def _make_run(self, tok_s, load_ms=100, prompt_ms=50, vram=500, ram=1000):
        r = RunResult("m", "code_01", "code", 1)
        r.tok_s = tok_s
        r.load_ms = load_ms
        r.prompt_ms = prompt_ms
        r.vram_after_mb = vram
        r.ram_after_mb = ram
        return r

    def test_compute_stats_avg(self):
        m = ModelResult(model="test:4b")
        m.runs = [self._make_run(10.0), self._make_run(20.0), self._make_run(30.0)]
        m.compute_stats()
        assert m.tok_s_avg == 20.0

    def test_compute_stats_std(self):
        m = ModelResult(model="test:4b")
        m.runs = [self._make_run(10.0), self._make_run(10.0)]
        m.compute_stats()
        assert m.tok_s_std == 0.0

    def test_compute_stats_min_max(self):
        m = ModelResult(model="test:4b")
        m.runs = [self._make_run(5.0), self._make_run(15.0)]
        m.compute_stats()
        assert m.tok_s_min == 5.0
        assert m.tok_s_max == 15.0

    def test_compute_stats_empty_runs(self):
        m = ModelResult(model="test:4b")
        m.compute_stats()
        assert m.tok_s_avg == 0.0

    def test_compute_stats_ignores_errors(self):
        m = ModelResult(model="test:4b")
        good = self._make_run(20.0)
        bad = RunResult("m", "code_01", "code", 2)
        bad.error = "HTTP 500"
        m.runs = [good, bad]
        m.compute_stats()
        assert m.tok_s_avg == 20.0
        assert m.error_count == 1

    def test_to_dict(self):
        m = ModelResult(model="test:4b")
        d = m.to_dict()
        assert "tok_s_avg" in d
        assert "runs" in d
        assert isinstance(d["runs"], list)


# ===========================================================================
#  _calc_tok_s
# ===========================================================================

class TestCalcTokS:
    def test_uses_eval_rate_when_present(self):
        assert _calc_tok_s({"eval_rate": 42.5}) == 42.5

    def test_fallback_to_count_duration(self):
        # 512 tokens in 10 seconds (10e9 nanoseconds) = 51.2 tok/s
        result = _calc_tok_s({"eval_count": 512, "eval_duration": 10_000_000_000})
        assert result == 51.2

    def test_zero_when_no_data(self):
        assert _calc_tok_s({}) == 0.0

    def test_zero_when_eval_rate_zero(self):
        # Should fall back to count/duration
        result = _calc_tok_s({"eval_rate": 0, "eval_count": 100,
                               "eval_duration": 5_000_000_000})
        assert result == 20.0

    def test_eval_rate_takes_priority(self):
        # Both present: eval_rate wins
        result = _calc_tok_s({"eval_rate": 99.0, "eval_count": 10,
                               "eval_duration": 1_000_000_000})
        assert result == 99.0


# ===========================================================================
#  run() -- fully mocked
# ===========================================================================

class TestRunnerSmoke:
    """Test the run() function with all I/O mocked."""

    def _fake_ollama_response(self, tok_s=15.0, tokens_out=200):
        """Build a fake Ollama /api/generate response."""
        eval_dur = int(tokens_out / tok_s * 1e9) if tok_s > 0 else 1_000_000_000
        return {
            "model": "fake:4b",
            "response": "x" * (tokens_out * 5),   # ~5 chars per token
            "eval_count": tokens_out,
            "eval_duration": eval_dur,
            "eval_rate": tok_s,
            "load_duration": 500_000_000,         # 500ms load
            "prompt_eval_count": 50,
            "prompt_eval_duration": 200_000_000,  # 200ms prompt
        }

    def test_single_model_single_prompt(self):
        prompt = get_prompt("code_01")
        config = RunnerConfig(
            models=["fake:4b"],
            prompts=[prompt],
            num_runs=1,
            save_dir="",
        )
        fake_resp = self._fake_ollama_response()

        with (
            patch("benchmark.runner._warmup", return_value=True),
            patch("benchmark.runner._http_post", return_value=(fake_resp, "")),
            patch("benchmark.runner._gpu_snap", return_value=(500, 4096, 30, 55)),
            patch("benchmark.runner._ram_snap", return_value=1200.0),
            patch("benchmark.runner._ram_free_mb", return_value=16000),
        ):
            session = run(config)

        assert len(session.models) == 1
        m = session.models[0]
        assert m.model == "fake:4b"
        assert not m.skipped
        assert len(m.runs) == 1
        assert m.runs[0].tok_s == 15.0
        assert m.runs[0].vram_before_mb == 500

    def test_warmup_failure_skips_model(self):
        config = RunnerConfig(
            models=["crash:4b"],
            prompts=[get_prompt("code_01")],
            num_runs=1,
        )
        with patch("benchmark.runner._warmup", return_value=False):
            session = run(config)

        assert session.models[0].skipped is True
        assert session.models[0].skip_reason == "warmup_failed"

    def test_multiple_models(self):
        prompts = [get_prompt("code_01")]
        config = RunnerConfig(
            models=["model_a:4b", "model_b:4b"],
            prompts=prompts,
            num_runs=1,
        )
        fake_resp = self._fake_ollama_response()
        with (
            patch("benchmark.runner._warmup", return_value=True),
            patch("benchmark.runner._http_post", return_value=(fake_resp, "")),
            patch("benchmark.runner._gpu_snap", return_value=(0, 0, 0, 0)),
            patch("benchmark.runner._ram_snap", return_value=0.0),
            patch("benchmark.runner._ram_free_mb", return_value=16000),
        ):
            session = run(config)

        assert len(session.models) == 2
        assert {m.model for m in session.models} == {"model_a:4b", "model_b:4b"}

    def test_http_error_recorded_in_run(self):
        config = RunnerConfig(
            models=["fake:4b"],
            prompts=[get_prompt("code_01")],
            num_runs=1,
        )
        with (
            patch("benchmark.runner._warmup", return_value=True),
            patch("benchmark.runner._http_post", return_value=(None, "HTTP 500: Internal Server Error")),
            patch("benchmark.runner._restart_ollama", return_value=True),
            patch("benchmark.runner._gpu_snap", return_value=(0, 0, 0, 0)),
            patch("benchmark.runner._ram_snap", return_value=0.0),
            patch("benchmark.runner._ram_free_mb", return_value=16000),
        ):
            session = run(config)

        m = session.models[0]
        assert any(r.error for r in m.runs)

    def test_session_timestamps(self):
        config = RunnerConfig(models=[], prompts=[])
        session = run(config)
        assert session.started_at != ""
        assert session.finished_at != ""

    def test_incremental_save(self, tmp_path):
        prompt = get_prompt("code_01")
        config = RunnerConfig(
            models=["fake:4b"],
            prompts=[prompt],
            num_runs=1,
            save_dir=str(tmp_path),
        )
        fake_resp = self._fake_ollama_response()
        with (
            patch("benchmark.runner._warmup", return_value=True),
            patch("benchmark.runner._http_post", return_value=(fake_resp, "")),
            patch("benchmark.runner._gpu_snap", return_value=(0, 0, 0, 0)),
            patch("benchmark.runner._ram_snap", return_value=0.0),
            patch("benchmark.runner._ram_free_mb", return_value=16000),
        ):
            run(config)

        saved_files = list(tmp_path.glob("bench_*.json"))
        assert len(saved_files) == 1
        content = json.loads(saved_files[0].read_text(encoding="utf-8"))
        assert content["model"] == "fake:4b"


# ===========================================================================
#  quick_rank
# ===========================================================================

class TestQuickRank:
    def _make_session(self, models_data):
        """models_data: list of (name, tok_s_avg, skipped)"""
        session = BenchmarkSession()
        for name, tok_s, skipped in models_data:
            m = ModelResult(model=name, skipped=skipped)
            m.tok_s_avg = tok_s
            session.models.append(m)
        return session

    def test_sorted_by_tok_s(self):
        session = self._make_session([
            ("slow:4b", 5.0, False),
            ("fast:4b", 40.0, False),
            ("mid:4b",  15.0, False),
        ])
        ranking = quick_rank(session)
        assert ranking[0]["model"] == "fast:4b"
        assert ranking[1]["model"] == "mid:4b"
        assert ranking[2]["model"] == "slow:4b"

    def test_skipped_excluded(self):
        session = self._make_session([
            ("good:4b", 20.0, False),
            ("bad:4b",   0.0, True),
        ])
        ranking = quick_rank(session)
        assert len(ranking) == 1
        assert ranking[0]["model"] == "good:4b"

    def test_empty_session(self):
        session = BenchmarkSession()
        assert quick_rank(session) == []

    def test_ranking_keys(self):
        session = self._make_session([("m:4b", 10.0, False)])
        r = quick_rank(session)
        # V2 adds empty + truncated keys
        assert {"model", "tier", "tok_s_avg", "ttft_ms", "vram_mb", "errors"}.issubset(r[0].keys())


# ===========================================================================
#  V2 -- family detection
# ===========================================================================

class TestDetectFamily:
    def test_gemma4(self):  assert _detect_family("gemma4:e2b")               == "gemma4"
    def test_phi4(self):    assert _detect_family("phi4-mini")                 == "phi4"
    def test_qwen3(self):   assert _detect_family("qwen3:4b")                  == "qwen3"
    def test_qwen2(self):   assert _detect_family("qwen2.5-coder:3b")          == "qwen2"
    def test_deepseek(self):assert _detect_family("deepseek-r1:8b")            == "deepseek"
    def test_gemma3(self):  assert _detect_family("gemma3:4b")                 == "gemma3"
    def test_unknown(self): assert _detect_family("llama3.2:3b")               == "default"


# ===========================================================================
#  V2 -- reasoning detection
# ===========================================================================

class TestIsReasoningModel:
    def test_qwen3_is_reasoning(self):          assert _is_reasoning_model("qwen3:4b") is True
    def test_deepseek_r1_is_reasoning(self):    assert _is_reasoning_model("deepseek-r1:8b") is True
    def test_phi4_reasoning_is_reasoning(self): assert _is_reasoning_model("phi4-mini-reasoning") is True
    def test_gemma4_not_reasoning(self):        assert _is_reasoning_model("gemma4:e2b") is False
    def test_gemma3_not_reasoning(self):        assert _is_reasoning_model("gemma3:4b") is False


# ===========================================================================
#  V2 -- adaptive timeouts
# ===========================================================================

class TestAdaptiveTimeout:
    def test_phi4_code(self):
        assert get_adaptive_timeout("phi4-mini", "code", is_cpu=False) == 900

    def test_deepseek_reasoning(self):
        t = get_adaptive_timeout("deepseek-r1:8b", "reasoning", is_cpu=True)
        assert t >= 3600

    def test_cpu_default_larger_than_gpu(self):
        t_cpu = get_adaptive_timeout("llama3.2:3b", "code", is_cpu=True)
        t_gpu = get_adaptive_timeout("llama3.2:3b", "code", is_cpu=False)
        assert t_cpu > t_gpu

    def test_min_120s(self):
        assert get_adaptive_timeout("unknown:1b", "code", is_cpu=False) >= 120

    def test_max_10800s(self):
        assert get_adaptive_timeout("deepseek-r1:70b", "reasoning", is_cpu=True) <= 10800


# ===========================================================================
#  V2 -- token multipliers
# ===========================================================================

class TestTokenMultiplier:
    def test_gemma4_x4(self):
        assert get_token_multiplier("gemma4:e2b", is_reasoning=False) == 4

    def test_qwen3_x4(self):
        assert get_token_multiplier("qwen3:4b", is_reasoning=False) == 4

    def test_reasoning_doubles(self):
        base = get_token_multiplier("gemma4:e2b", is_reasoning=False)
        with_r = get_token_multiplier("gemma4:e2b", is_reasoning=True)
        assert with_r == base * 2

    def test_default_x1(self):
        assert get_token_multiplier("llama3.2:3b", is_reasoning=False) == 1

    def test_deepseek_reasoning_high_multiplier(self):
        mult = get_token_multiplier("deepseek-r1:8b", is_reasoning=True)
        assert mult >= 2


# ===========================================================================
#  V2 -- response saving
# ===========================================================================

class TestSaveResponse:
    def test_creates_file(self, tmp_path):
        path = _save_response(
            str(tmp_path), "gemma4:e2b", "code_01", 1,
            "def foo(): pass", "stop"
        )
        assert os.path.exists(path)

    def test_file_contains_content(self, tmp_path):
        _save_response(str(tmp_path), "gemma4:e2b", "code_01", 1,
                       "def foo(): pass", "stop")
        files = list(tmp_path.glob("*.txt"))
        assert len(files) == 1
        # Check file content
        content = files[0].read_text(encoding="utf-8")
        assert "def foo(): pass" in content
        assert "gemma4:e2b" in content
        # Check safe model name is in the filename (not the content)
        assert "gemma4_e2b" in files[0].name

    def test_safe_model_name(self, tmp_path):
        path = _save_response(
            str(tmp_path), "qwen3:14b", "debug_01", 2,
            "fixed code", "stop"
        )
        assert ":" not in os.path.basename(path)

    def test_empty_content_returns_empty_string(self, tmp_path):
        result = _save_response(str(tmp_path), "m", "p", 1, "", "stop")
        assert result == ""

    def test_no_save_dir_returns_empty(self):
        result = _save_response("", "m", "p", 1, "hello", "stop")
        assert result == ""

    def test_header_contains_metadata(self, tmp_path):
        _save_response(str(tmp_path), "gemma4:e2b", "code_01", 3,
                       "response text", "length")
        files = list(tmp_path.glob("*.txt"))
        content = files[0].read_text(encoding="utf-8")
        assert "DONE_RSN  : length" in content
        assert "RUN       : 3" in content


# ===========================================================================
#  V2 -- dry run mode
# ===========================================================================

class TestDryRun:
    def test_dry_run_returns_empty_session(self, capsys):
        from benchmark.prompts import get_prompt
        config = RunnerConfig(
            models=["gemma4:e2b", "qwen3:4b"],
            prompts=[get_prompt("code_01")],
            dry_run=True,
        )
        session = run(config)
        assert isinstance(session, BenchmarkSession)
        assert session.models == []

    def test_dry_run_prints_config(self, capsys):
        from benchmark.prompts import get_prompt
        config = RunnerConfig(
            models=["gemma4:e2b"],
            prompts=[get_prompt("code_01")],
            dry_run=True,
        )
        run(config)
        out = capsys.readouterr().out
        assert "DRYRUN" in out
        assert "gemma4:e2b" in out
        assert "timeout" in out

    def test_dry_run_no_http_calls(self):
        from benchmark.prompts import get_prompt
        config = RunnerConfig(
            models=["gemma4:e2b"],
            prompts=[get_prompt("code_01")],
            dry_run=True,
        )
        with patch("benchmark.runner._http_post") as mock_http:
            run(config)
        mock_http.assert_not_called()


# ===========================================================================
#  V2 -- RunResult new fields
# ===========================================================================

class TestRunResultV2:
    def _make(self, **kw):
        defaults = dict(model="m", prompt_id="p", prompt_category="code", run_index=1)
        defaults.update(kw)
        return RunResult(**defaults)

    def test_done_reason_default_empty(self):
        assert self._make().done_reason == ""

    def test_gpu_temp_default_zero(self):
        assert self._make().gpu_temp_c == 0

    def test_tok_multiplier_in_dict(self):
        r = self._make(tok_multiplier=4)
        assert r.to_dict()["tok_multiplier"] == 4

    def test_num_predict_used_in_dict(self):
        r = self._make(num_predict_used=2048)
        assert r.to_dict()["num_predict_used"] == 2048

    def test_response_path_in_dict(self):
        r = self._make(response_path="/tmp/foo.txt")
        assert r.to_dict()["response_path"] == "/tmp/foo.txt"


# ===========================================================================
#  V2 -- ModelResult empty/truncated tracking
# ===========================================================================

class TestModelResultV2:
    def _run(self, tok_s=10.0, done_reason="stop", resp_len=200, error=""):
        r = RunResult("m", "code_01", "code", 1)
        r.tok_s = tok_s; r.done_reason = done_reason
        r.response_length = resp_len; r.error = error
        r.load_ms = 100; r.prompt_ms = 50
        return r

    def test_empty_count(self):
        m = ModelResult("m")
        m.runs = [self._run(resp_len=200), self._run(resp_len=0)]
        m.compute_stats()
        assert m.empty_count == 1

    def test_truncated_count(self):
        m = ModelResult("m")
        m.runs = [self._run(done_reason="length"), self._run(done_reason="stop")]
        m.compute_stats()
        assert m.truncated_count == 1

    def test_both_in_to_dict(self):
        m = ModelResult("m")
        m.runs = [self._run()]
        m.compute_stats()
        d = m.to_dict()
        assert "empty_count" in d
        assert "truncated_count" in d


# ===========================================================================
#  V2 -- RAM safety skip
# ===========================================================================

class TestRamSafety:
    def test_skips_model_when_ram_too_low(self):
        from benchmark.prompts import get_prompt
        config = RunnerConfig(
            models=["gemma4:e2b"],
            prompts=[get_prompt("code_01")],
            num_runs=1,
        )
        # Simulate RAM below threshold
        with patch("benchmark.runner._ram_free_mb", return_value=RAM_FREE_MIN_MB - 100):
            session = run(config)
        assert len(session.models) == 1
        assert session.models[0].skipped is True
        assert "ram_free" in session.models[0].skip_reason


# ===========================================================================
#  V9 -- Corrections critiques portees depuis run_benchmarkV9.ps1
# ===========================================================================

class TestV9Corrections:
    """Verifie que les fixes V9 sont bien appliques."""

    # C1 -- qwen3 token multiplier 3->4
    def test_qwen3_multiplier_is_4(self):
        assert get_token_multiplier("qwen3:4b", is_reasoning=False) == 4

    def test_qwen3_multiplier_reasoning_is_8(self):
        # is_reasoning double le multiplicateur : 4 x2 = 8
        assert get_token_multiplier("qwen3:14b", is_reasoning=True) == 8

    # C1 -- gemma4 reste a x4
    def test_gemma4_multiplier_still_4(self):
        assert get_token_multiplier("gemma4:e2b", is_reasoning=False) == 4

    # C3 -- phi3 detecte comme phi4
    def test_phi3_maps_to_phi4_family(self):
        assert _detect_family("phi3:mini") == "phi4"

    # FIX-7 -- gemma4:e4b detecte comme gemma4 (pas gemma3)
    def test_gemma4_e4b_family(self):
        assert _detect_family("gemma4:e4b") == "gemma4"

    # C2 -- constantes de seuil V9
    def test_ram_free_min_is_3500(self):
        from benchmark.runner import RAM_FREE_MIN_MB
        assert RAM_FREE_MIN_MB == 3_500

    def test_ollama_ram_max_is_11000(self):
        from benchmark.runner import OLLAMA_RAM_MAX_MB
        assert OLLAMA_RAM_MAX_MB == 11_000

    def test_has_empty_and_truncated_keys(self):
        session = BenchmarkSession()
        mr = ModelResult(model="m:4b")
        mr.tok_s_avg = 10.0
        mr.empty_count = 1
        mr.truncated_count = 2
        session.models.append(mr)
        r = quick_rank(session)
        assert "empty" in r[0]
        assert "truncated" in r[0]
