"""
tests/test_reporter.py
Tests for reporter.py -- JSON save/load and HTML generation.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.runner import BenchmarkSession, ModelResult, RunResult
from recommender.profiles import ProfileResult, Recommendation, ScoredModel
import reporter as R


# ===========================================================================
#  Helpers
# ===========================================================================

def _make_session() -> BenchmarkSession:
    s = BenchmarkSession(
        started_at="2026-04-26T00:30:00",
        finished_at="2026-04-26T01:00:00",
    )
    mr = ModelResult(model="gemma4:e2b", tier="GPU")
    mr.tok_s_avg   = 38.4
    mr.tok_s_std   = 1.2
    mr.ttft_avg_ms = 420.0
    mr.vram_avg_mb = 1580.0
    mr.ram_avg_mb  = 1240.0
    mr.error_count = 0
    r = RunResult("gemma4:e2b", "code_01", "code", 1)
    r.tok_s = 38.4
    mr.runs = [r]
    s.models.append(mr)
    return s


def _make_profile_result() -> ProfileResult:
    sm = ScoredModel(
        model="gemma4:e2b", tier="GPU",
        tok_s_avg=38.4, tok_s_std=1.2,
        ttft_avg_ms=420.0, vram_avg_mb=1580.0,
        ram_avg_mb=1240.0, error_count=0,
        score_final=0.95, speed_label="fast",
        speed_description="GPU, comfortable for chat",
    )
    recs = {
        "FAST":    Recommendation("FAST",    "gemma4:e2b",  tok_s=38.4, score=0.95, reason="Best"),
        "QUALITY": Recommendation("QUALITY", "qwen3:30b",   tok_s=2.1,  score=0.60, reason="Largest"),
        "CODING":  Recommendation("CODING",  "gemma4:e2b",  tok_s=38.4, score=0.90, reason="Code"),
    }
    return ProfileResult(
        hardware_tier="GPU_MID",
        scored_models=[sm],
        recommendations=recs,
    )


def _fake_hw() -> dict:
    return {
        "os_name": "Windows", "os_version": "11",
        "cpu_name": "Intel Xeon", "cpu_cores": 8,
        "ram_total_gb": 24, "tier": "GPU_MID",
        "primary_gpu": {
            "name": "Quadro M2000M",
            "vram_total_mb": 4096,
            "vram_free_mb": 782,
            "backend": "cuda",
        },
    }


def _make_full_data() -> dict:
    """Simulate a complete saved session dict."""
    return {
        "modelfit_version": "1.0.0",
        "saved_at": "20260426_010000",
        "hardware": _fake_hw(),
        "session": _make_session().to_dict(),
        "recommendations": {
            "FAST":    {"model": "gemma4:e2b",  "tok_s": 38.4, "reason": "Best overall"},
            "QUALITY": {"model": "qwen3:30b",   "tok_s": 2.1,  "reason": "Largest usable"},
            "CODING":  {"model": "gemma4:e2b",  "tok_s": 38.4, "reason": "Best on code"},
        },
        "ranking": [
            {"rank": 1, "model": "gemma4:e2b", "tier": "GPU",
             "tok_s_avg": 38.4, "score": 0.95, "speed_label": "fast", "vram_mb": 1580},
        ],
    }


# ===========================================================================
#  save_session
# ===========================================================================

class TestSaveSession:
    def test_creates_json_file(self, tmp_path):
        session = _make_session()
        path = R.save_session(session, out_dir=str(tmp_path))
        assert os.path.exists(path)
        assert path.endswith(".json")

    def test_json_is_valid(self, tmp_path):
        session = _make_session()
        path = R.save_session(session, out_dir=str(tmp_path))
        with open(path) as f:
            data = json.load(f)
        assert "session" in data
        assert "modelfit_version" in data

    def test_includes_ranking_when_profile_given(self, tmp_path):
        session = _make_session()
        pr      = _make_profile_result()
        path    = R.save_session(session, profile_result=pr, out_dir=str(tmp_path))
        with open(path) as f:
            data = json.load(f)
        assert len(data["ranking"]) == 1
        assert data["ranking"][0]["model"] == "gemma4:e2b"

    def test_includes_hardware(self, tmp_path):
        session = _make_session()
        hw      = _fake_hw()
        path    = R.save_session(session, hardware_dict=hw, out_dir=str(tmp_path))
        with open(path) as f:
            data = json.load(f)
        assert data["hardware"]["os_name"] == "Windows"

    def test_filename_contains_timestamp(self, tmp_path):
        session = _make_session()
        path    = R.save_session(session, out_dir=str(tmp_path))
        fname   = os.path.basename(path)
        assert fname.startswith("session_")


# ===========================================================================
#  load_last_session
# ===========================================================================

class TestLoadLastSession:
    def test_returns_none_when_empty(self, tmp_path):
        assert R.load_last_session(str(tmp_path)) is None

    def test_loads_most_recent(self, tmp_path):
        for name in ["session_20260425_000000.json", "session_20260426_000000.json"]:
            (tmp_path / name).write_text(
                json.dumps({"saved_at": name[8:22]}), encoding="utf-8"
            )
        data = R.load_last_session(str(tmp_path))
        assert data is not None
        assert "20260426" in data["saved_at"]

    def test_ignores_non_session_files(self, tmp_path):
        (tmp_path / "report_20260426.html").write_text("<html>", encoding="utf-8")
        assert R.load_last_session(str(tmp_path)) is None

    def test_returns_dict(self, tmp_path):
        (tmp_path / "session_20260426_010000.json").write_text(
            json.dumps({"saved_at": "20260426_010000", "session": {}}),
            encoding="utf-8",
        )
        data = R.load_last_session(str(tmp_path))
        assert isinstance(data, dict)


# ===========================================================================
#  render_summary
# ===========================================================================

class TestRenderSummary:
    def test_contains_model_name(self):
        data = _make_full_data()
        s = R.render_summary(data)
        assert "gemma4:e2b" in s

    def test_contains_recommendations(self):
        data = _make_full_data()
        s = R.render_summary(data)
        assert "FAST" in s
        assert "QUALITY" in s
        assert "CODING" in s

    def test_contains_tok_s(self):
        data = _make_full_data()
        s = R.render_summary(data)
        assert "38.4" in s

    def test_contains_hardware_info(self):
        data = _make_full_data()
        s = R.render_summary(data)
        assert "Windows" in s
        assert "GPU_MID" in s

    def test_contains_ranking_bar(self):
        data = _make_full_data()
        s = R.render_summary(data)
        assert "#1" in s

    def test_returns_string(self):
        assert isinstance(R.render_summary({}), str)

    def test_empty_data_no_crash(self):
        s = R.render_summary({})
        assert isinstance(s, str)


# ===========================================================================
#  generate_html
# ===========================================================================

class TestGenerateHtml:
    def test_returns_html_string(self):
        data = _make_full_data()
        html = R.generate_html(data)
        assert isinstance(html, str)
        assert html.startswith("<!DOCTYPE html>")

    def test_contains_model_name(self):
        data = _make_full_data()
        html = R.generate_html(data)
        assert "gemma4:e2b" in html

    def test_contains_recommendations(self):
        data = _make_full_data()
        html = R.generate_html(data)
        assert "FAST" in html
        assert "QUALITY" in html
        assert "CODING" in html

    def test_contains_hardware_info(self):
        data = _make_full_data()
        html = R.generate_html(data)
        assert "Quadro M2000M" in html
        assert "Windows" in html

    def test_no_external_scripts(self):
        data = _make_full_data()
        html = R.generate_html(data)
        assert "cdn." not in html
        assert '<script src' not in html

    def test_self_contained(self):
        data = _make_full_data()
        html = R.generate_html(data)
        assert "<style>" in html
        assert "</html>" in html

    def test_xss_escaping(self):
        data = _make_full_data()
        data["hardware"]["os_name"] = "<script>alert(1)</script>"
        html = R.generate_html(data)
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html

    def test_empty_data_no_crash(self):
        html = R.generate_html({})
        assert "<!DOCTYPE html>" in html


# ===========================================================================
#  save_html
# ===========================================================================

class TestSaveHtml:
    def test_creates_html_file(self, tmp_path):
        data = _make_full_data()
        path = R.save_html(data, out_dir=str(tmp_path))
        assert os.path.exists(path)
        assert path.endswith(".html")

    def test_html_file_is_valid(self, tmp_path):
        data = _make_full_data()
        path = R.save_html(data, out_dir=str(tmp_path))
        content = open(path, encoding="utf-8").read()
        assert "<!DOCTYPE html>" in content
        assert "gemma4:e2b" in content

    def test_filename_starts_with_report(self, tmp_path):
        data = _make_full_data()
        path = R.save_html(data, out_dir=str(tmp_path))
        assert os.path.basename(path).startswith("report_")
