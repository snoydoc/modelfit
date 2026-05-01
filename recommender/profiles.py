"""
recommender/profiles.py
Scoring engine and recommendation logic for Modelfit.
Takes a BenchmarkSession + HardwareProfile and produces
three recommendations: FAST, QUALITY, CODING.
Pure stdlib -- zero external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from benchmark.runner import BenchmarkSession, ModelResult
from detect.hardware import HardwareProfile


# ---------------------------------------------------------------------------
#  Scoring weights
#  Score = w_speed * tok_s_norm + w_ttft * ttft_norm + w_stability * stab_norm
# ---------------------------------------------------------------------------

W_SPEED     = 0.60
W_TTFT      = 0.20
W_STABILITY = 0.20

# Minimum tok/s to be considered usable at all
MIN_TOK_S_USABLE = 0.5

# ---------------------------------------------------------------------------
#  Target thresholds for adaptive selection (modelfit run)
#  The adaptive loop stops when the best model meets the target.
#  Values: min_tok_s (tokens/s) + min_score (normalised 0-1)
# ---------------------------------------------------------------------------
TARGET_THRESHOLDS: dict[str, dict[str, float]] = {
    "fast":     {"min_tok_s": 8.0,  "min_score": 0.60},  # interactif, chat temps-reel
    "balanced": {"min_tok_s": 3.0,  "min_score": 0.45},  # defaut -- bon compromis
    "quality":  {"min_tok_s": 1.5,  "min_score": 0.30},  # prend son temps, max qualite
}

# Thresholds for human-readable speed labels
SPEED_LABELS = [
    (40.0, "blazing",  "Full GPU, interactive"),
    (20.0, "fast",     "GPU, comfortable for chat"),
    (10.0, "moderate", "Hybrid or small GPU"),
    (3.0,  "slow",     "CPU mode, usable for batch"),
    (0.0,  "very slow","CPU only, overnight tasks"),
]


# ---------------------------------------------------------------------------
#  Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ScoredModel:
    model: str
    tier: str
    tok_s_avg: float
    tok_s_std: float
    ttft_avg_ms: float
    vram_avg_mb: float
    ram_avg_mb: float
    error_count: int

    # Normalised scores (0.0 - 1.0)
    score_speed: float = 0.0
    score_ttft: float = 0.0
    score_stability: float = 0.0
    score_final: float = 0.0

    # Per-category scores (from individual prompt results)
    score_coding: float = 0.0       # avg score on code + debug prompts
    score_reasoning: float = 0.0
    score_chat: float = 0.0

    speed_label: str = ""
    speed_description: str = ""

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "tier": self.tier,
            "tok_s_avg": self.tok_s_avg,
            "tok_s_std": self.tok_s_std,
            "ttft_avg_ms": self.ttft_avg_ms,
            "vram_avg_mb": self.vram_avg_mb,
            "ram_avg_mb": self.ram_avg_mb,
            "error_count": self.error_count,
            "score_speed": round(self.score_speed, 3),
            "score_ttft": round(self.score_ttft, 3),
            "score_stability": round(self.score_stability, 3),
            "score_final": round(self.score_final, 3),
            "score_coding": round(self.score_coding, 3),
            "score_reasoning": round(self.score_reasoning, 3),
            "score_chat": round(self.score_chat, 3),
            "speed_label": self.speed_label,
            "speed_description": self.speed_description,
        }


@dataclass
class Recommendation:
    """
    One specific recommendation (FAST / QUALITY / CODING).
    A recommendation may be None if no suitable model was found.
    """
    role: str                       # "FAST" | "QUALITY" | "CODING"
    model: Optional[str]
    tok_s: float = 0.0
    score: float = 0.0
    reason: str = ""
    alternatives: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "model": self.model,
            "tok_s": self.tok_s,
            "score": round(self.score, 3),
            "reason": self.reason,
            "alternatives": self.alternatives,
        }


@dataclass
class ProfileResult:
    """Full output of the recommender for one benchmark session."""
    hardware_tier: str
    scored_models: list[ScoredModel]
    recommendations: dict[str, Recommendation]   # "FAST" | "QUALITY" | "CODING"

    def to_dict(self) -> dict:
        return {
            "hardware_tier": self.hardware_tier,
            "scored_models": [m.to_dict() for m in self.scored_models],
            "recommendations": {
                k: v.to_dict() for k, v in self.recommendations.items()
            },
        }

    def best_model(self) -> Optional["ScoredModel"]:
        """Return the top-scored model, or None if no candidates."""
        return self.scored_models[0] if self.scored_models else None

    def meets_target(self, target: str = "balanced") -> bool:
        """
        Return True if the best model meets the target threshold.

        Used by 'modelfit run' as the adaptive loop stop criterion.

        Args:
            target: "fast" | "balanced" | "quality"
                    Unknown values fall back to "balanced".

        Returns:
            True  -> loop can stop, this model is good enough
            False -> continue to the next candidate
        """
        thresholds = TARGET_THRESHOLDS.get(target, TARGET_THRESHOLDS["balanced"])
        best = self.best_model()
        if best is None:
            return False
        return (
            best.tok_s_avg   >= thresholds["min_tok_s"] and
            best.score_final >= thresholds["min_score"]
        )

    def summary(self) -> str:
        lines = [f"Hardware tier : {self.hardware_tier}", ""]
        for role, rec in self.recommendations.items():
            if rec.model:
                lines.append(f"  {role:<10} -> {rec.model:<45} ({rec.tok_s:.1f} tok/s)")
                lines.append(f"             {rec.reason}")
            else:
                lines.append(f"  {role:<10} -> (no suitable model found)")
        lines.append("")
        lines.append("Full ranking :")
        for i, m in enumerate(self.scored_models, 1):
            lines.append(
                f"  #{i:<2} {m.model:<45} "
                f"{m.tok_s_avg:>6.1f} tok/s  "
                f"score={m.score_final:.3f}  "
                f"[{m.speed_label}]"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
#  Normalisation helpers
# ---------------------------------------------------------------------------

def _normalise(values: list[float], higher_is_better: bool = True) -> list[float]:
    """
    Min-max normalise a list of floats to [0, 1].
    If all values are equal, return [1.0, ...].
    higher_is_better=False inverts the scale (used for TTFT).
    """
    if not values:
        return []
    mn, mx = min(values), max(values)
    if mx == mn:
        return [1.0] * len(values)
    norm = [(v - mn) / (mx - mn) for v in values]
    if not higher_is_better:
        norm = [1.0 - n for n in norm]
    return norm


def _speed_label(tok_s: float) -> tuple[str, str]:
    for threshold, label, desc in SPEED_LABELS:
        if tok_s >= threshold:
            return label, desc
    return "very slow", "CPU only, overnight tasks"


# ---------------------------------------------------------------------------
#  Per-category scoring
# ---------------------------------------------------------------------------

_CODING_CATEGORIES    = {"code", "debug"}
_REASONING_CATEGORIES = {"reasoning"}
_CHAT_CATEGORIES      = {"chat", "summarization", "multilingual"}


def _category_tok_s(model_result: ModelResult, categories: set[str]) -> float:
    """
    Return average tok/s for runs belonging to given prompt categories.
    Returns 0.0 if no matching runs.
    """
    runs = [
        r for r in model_result.runs
        if r.prompt_category in categories and r.tok_s > 0 and not r.error
    ]
    if not runs:
        return 0.0
    return sum(r.tok_s for r in runs) / len(runs)


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def score(
    session: BenchmarkSession,
    profile: Optional[HardwareProfile] = None,
) -> ProfileResult:
    """
    Score all models in a BenchmarkSession and produce recommendations.

    Args:
        session: Completed BenchmarkSession from benchmark.runner.run()
        profile: HardwareProfile from detect.hardware.detect()
                 Used only for the tier label in the result.

    Returns:
        ProfileResult with scored_models (ranked) and recommendations.
    """
    hardware_tier = profile.tier if profile else "unknown"

    # -----------------------------------------------------------------------
    # Step 1 : Build ScoredModel list from session
    # -----------------------------------------------------------------------
    candidates: list[ScoredModel] = []

    for mr in session.models:
        if mr.skipped:
            continue
        if mr.tok_s_avg < MIN_TOK_S_USABLE:
            continue

        label, desc = _speed_label(mr.tok_s_avg)

        sm = ScoredModel(
            model=mr.model,
            tier=mr.tier,
            tok_s_avg=mr.tok_s_avg,
            tok_s_std=mr.tok_s_std,
            ttft_avg_ms=mr.ttft_avg_ms,
            vram_avg_mb=mr.vram_avg_mb,
            ram_avg_mb=mr.ram_avg_mb,
            error_count=mr.error_count,
            speed_label=label,
            speed_description=desc,
        )

        # Per-category scores (raw tok/s, will be normalised below)
        sm.score_coding    = _category_tok_s(mr, _CODING_CATEGORIES)
        sm.score_reasoning = _category_tok_s(mr, _REASONING_CATEGORIES)
        sm.score_chat      = _category_tok_s(mr, _CHAT_CATEGORIES)

        candidates.append(sm)

    if not candidates:
        return ProfileResult(
            hardware_tier=hardware_tier,
            scored_models=[],
            recommendations={
                "FAST":    Recommendation("FAST",    None, reason="No usable models found"),
                "QUALITY": Recommendation("QUALITY", None, reason="No usable models found"),
                "CODING":  Recommendation("CODING",  None, reason="No usable models found"),
            },
        )

    # -----------------------------------------------------------------------
    # Step 2 : Normalise global scores
    # -----------------------------------------------------------------------
    tok_s_list    = [c.tok_s_avg    for c in candidates]
    ttft_list     = [c.ttft_avg_ms  for c in candidates]
    stab_list     = [
        # Stability = 1 - (std / avg), clamped to [0, 1]
        max(0.0, 1.0 - (c.tok_s_std / c.tok_s_avg)) if c.tok_s_avg > 0 else 0.0
        for c in candidates
    ]

    norm_speed = _normalise(tok_s_list,   higher_is_better=True)
    norm_ttft  = _normalise(ttft_list,    higher_is_better=False)
    norm_stab  = _normalise(stab_list,    higher_is_better=True)

    for i, sm in enumerate(candidates):
        sm.score_speed     = norm_speed[i]
        sm.score_ttft      = norm_ttft[i]
        sm.score_stability = norm_stab[i]
        sm.score_final     = (
            W_SPEED     * sm.score_speed +
            W_TTFT      * sm.score_ttft  +
            W_STABILITY * sm.score_stability
        )

    # Normalise per-category scores across candidates
    for attr, values in [
        ("score_coding",    [c.score_coding    for c in candidates]),
        ("score_reasoning", [c.score_reasoning for c in candidates]),
        ("score_chat",      [c.score_chat      for c in candidates]),
    ]:
        normed = _normalise(values, higher_is_better=True)
        for i, sm in enumerate(candidates):
            setattr(sm, attr, normed[i])

    # Sort by final score descending
    candidates.sort(key=lambda c: c.score_final, reverse=True)

    # -----------------------------------------------------------------------
    # Step 3 : Build recommendations
    # -----------------------------------------------------------------------

    def _top(scored: list[ScoredModel], key: str) -> Optional[ScoredModel]:
        """Return model with highest value for 'key' attribute."""
        valid = [c for c in scored if not c.error_count > len(session.models)]
        if not valid:
            return None
        return max(valid, key=lambda c: getattr(c, key))

    # FAST : best overall score (lowest latency + highest throughput)
    fast = candidates[0] if candidates else None

    # QUALITY : best score among models with tok_s >= 1.5 tok/s
    #           (i.e. usable even if slow -- excludes unusably slow models)
    quality_pool = [c for c in candidates if c.tok_s_avg >= 1.5]
    # Among quality pool, prefer models with more parameters
    # (approximated by lower tok/s -- bigger = slower on CPU)
    quality_pool_sorted = sorted(quality_pool, key=lambda c: c.tok_s_avg)
    quality = quality_pool_sorted[0] if quality_pool_sorted else fast

    # CODING : best score_coding
    coding_pool = sorted(candidates, key=lambda c: c.score_coding, reverse=True)
    coding = coding_pool[0] if coding_pool else fast

    def _alternatives(winner: Optional[ScoredModel], pool: list[ScoredModel], n: int = 2) -> list[str]:
        if not winner:
            return [c.model for c in pool[:n]]
        return [c.model for c in pool if c.model != winner.model][:n]

    recommendations: dict[str, Recommendation] = {}

    if fast:
        recommendations["FAST"] = Recommendation(
            role="FAST",
            model=fast.model,
            tok_s=fast.tok_s_avg,
            score=fast.score_final,
            reason=(
                f"{fast.tok_s_avg:.1f} tok/s ({fast.speed_label}) -- "
                f"best overall score for daily use and chat"
            ),
            alternatives=_alternatives(fast, candidates),
        )
    else:
        recommendations["FAST"] = Recommendation("FAST", None, reason="No usable models")

    if quality:
        recommendations["QUALITY"] = Recommendation(
            role="QUALITY",
            model=quality.model,
            tok_s=quality.tok_s_avg,
            score=quality.score_final,
            reason=(
                f"{quality.tok_s_avg:.1f} tok/s ({quality.speed_label}) -- "
                f"largest usable model for complex tasks"
            ),
            alternatives=_alternatives(quality, quality_pool_sorted),
        )
    else:
        recommendations["QUALITY"] = Recommendation("QUALITY", None, reason="No usable models")

    if coding:
        recommendations["CODING"] = Recommendation(
            role="CODING",
            model=coding.model,
            tok_s=coding.tok_s_avg,
            score=coding.score_coding,
            reason=(
                f"{coding.tok_s_avg:.1f} tok/s -- "
                f"best score on code + debug prompts"
            ),
            alternatives=_alternatives(coding, coding_pool),
        )
    else:
        recommendations["CODING"] = Recommendation("CODING", None, reason="No usable models")

    return ProfileResult(
        hardware_tier=hardware_tier,
        scored_models=candidates,
        recommendations=recommendations,
    )
