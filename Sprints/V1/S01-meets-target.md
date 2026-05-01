# Sprint S01 — `meets_target()` dans `profiles.py`

## Objectif

Ajouter la capacité à `ProfileResult` de se comparer à un seuil cible.
C'est le **critère d'arrêt** de la boucle adaptative de `modelfit run`.

Sans ce mécanisme, la boucle ne sait pas quand s'arrêter.

---

## Fichier modifié

`recommender/profiles.py`

---

## Aucun fichier existant cassé

Le scoring, les recommandations FAST/QUALITY/CODING et `summary()` ne changent pas.
On ajoute uniquement :
- une constante `TARGET_THRESHOLDS`
- une méthode `ProfileResult.meets_target()`
- une méthode `ProfileResult.best_model()` (helper pour cmd_run)

---

## Implémentation

### 1. Ajouter `TARGET_THRESHOLDS` après les constantes existantes

```python
# ---------------------------------------------------------------------------
#  Target thresholds for adaptive selection (modelfit run)
#  The loop stops when the best model meets the target.
# ---------------------------------------------------------------------------
TARGET_THRESHOLDS: dict[str, dict[str, float]] = {
    "fast":     {"min_tok_s": 8.0,  "min_score": 0.60},
    "balanced": {"min_tok_s": 3.0,  "min_score": 0.45},
    "quality":  {"min_tok_s": 1.5,  "min_score": 0.30},
}
```

### 2. Ajouter deux méthodes sur `ProfileResult`

```python
def best_model(self) -> Optional[ScoredModel]:
    """Return the top-scored model, or None if no candidates."""
    return self.scored_models[0] if self.scored_models else None

def meets_target(self, target: str = "balanced") -> bool:
    """
    Return True if the best model in this result meets the target threshold.

    Args:
        target: "fast" | "balanced" | "quality"
                Defaults to "balanced".

    Returns:
        True  → boucle adaptative peut s'arrêter
        False → continuer vers le prochain candidat
    """
    thresholds = TARGET_THRESHOLDS.get(target, TARGET_THRESHOLDS["balanced"])
    best = self.best_model()
    if best is None:
        return False
    return (
        best.tok_s_avg  >= thresholds["min_tok_s"] and
        best.score_final >= thresholds["min_score"]
    )
```

---

## Tests à écrire

Fichier : `tests/test_recommender.py`
Classe : `TestMeetsTarget`

```
test_meets_target_balanced_above_both_thresholds   → True
test_meets_target_balanced_below_tok_s             → False  (tok_s=2.0 < 3.0)
test_meets_target_balanced_below_score             → False  (score=0.30 < 0.45)
test_meets_target_fast_accepts_high_speed          → True   (tok_s=10.0)
test_meets_target_fast_rejects_moderate_speed      → False  (tok_s=5.0 < 8.0)
test_meets_target_quality_accepts_slow_model       → True   (tok_s=2.0 >= 1.5)
test_meets_target_no_candidates_returns_false      → False  (scored_models=[])
test_meets_target_unknown_target_falls_back_balanced → comportement "balanced"
```

### Pattern de test (exemple)

```python
def _make_profile_result(tok_s: float, score: float) -> ProfileResult:
    sm = ScoredModel(
        model="test:4b", tier="GPU_MID",
        tok_s_avg=tok_s, tok_s_std=0.1,
        ttft_avg_ms=200, vram_avg_mb=2000, ram_avg_mb=0,
        error_count=0, score_final=score,
    )
    return ProfileResult(
        hardware_tier="GPU_MID",
        scored_models=[sm],
        recommendations={},
    )

def test_meets_target_balanced_above_both_thresholds():
    result = _make_profile_result(tok_s=5.0, score=0.60)
    assert result.meets_target("balanced") is True

def test_meets_target_balanced_below_tok_s():
    result = _make_profile_result(tok_s=2.0, score=0.60)
    assert result.meets_target("balanced") is False
```

---

## Critères de done

- [ ] `TARGET_THRESHOLDS` ajouté dans `profiles.py`
- [ ] `ProfileResult.best_model()` ajouté
- [ ] `ProfileResult.meets_target()` ajouté
- [ ] 8 tests écrits et passants
- [ ] `pytest tests/test_recommender.py` : 0 régression
- [ ] `pytest` global : 0 régression (195+ passed)
