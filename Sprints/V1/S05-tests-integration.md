# Sprint S05 — Tests d'intégration `cmd_run`

## Objectif

Tester la commande `cmd_run` de bout en bout avec des mocks.
Valider la logique de boucle, l'arrêt sur seuil, la gestion des cas limites.

**Dépendance** : S04 doit être terminé.

---

## Fichier modifié

`tests/test_cli.py`

---

## Stratégie de mock

`cmd_run` orchestre plusieurs modules. On mock chaque couche :

| Module | Mock |
|--------|------|
| `detect.hardware.detect` | `MagicMock()` → profil GPU_MID |
| `detect.ollama_check.check` | `MagicMock(installed=True, api_reachable=True)` |
| `detect.models_catalog.fetch` | `MagicMock()` → liste de candidats contrôlée |
| `recommender.installer.is_installed_locally` | `True` par défaut (pas de pull) |
| `recommender.installer.pull` | `MagicMock(return_value=True)` |
| `benchmark.runner.run` | `MagicMock()` → session synthétique |
| `recommender.profiles.score` | `MagicMock()` → ProfileResult synthétique |

---

## Helpers de test

```python
# -----------------------------------------------------------------------
#  Helpers
# -----------------------------------------------------------------------

def _make_args(target="balanced", auto_pull=False, dry_run=False, full_bench=False):
    """Simule argparse.Namespace pour cmd_run."""
    from argparse import Namespace
    return Namespace(
        target=target,
        auto_pull=auto_pull,
        dry_run=dry_run,
        full_bench=full_bench,
    )


def _make_catalog_model(name: str, vram_mb: int, fits_gpu: bool = True):
    from detect.models_catalog import ModelCandidate
    return ModelCandidate(
        name=name, family="test", param_size="4b",
        estimated_vram_mb=vram_mb, estimated_ram_mb=vram_mb * 2,
        fits_gpu=fits_gpu, fits_cpu=not fits_gpu,
    )


def _make_profile_result(tok_s: float, score: float, model: str = "test:4b"):
    from recommender.profiles import ProfileResult, ScoredModel, Recommendation
    sm = ScoredModel(
        model=model, tier="GPU_MID",
        tok_s_avg=tok_s, tok_s_std=0.2,
        ttft_avg_ms=300, vram_avg_mb=2000, ram_avg_mb=0,
        error_count=0, score_final=score, speed_label="fast",
        speed_description="GPU, comfortable for chat",
    )
    return ProfileResult(
        hardware_tier="GPU_MID",
        scored_models=[sm],
        recommendations={},
    )
```

---

## Tests à écrire

Classe : `TestCmdRun`

### Test 1 — Arrêt au premier modèle si seuil atteint

```python
def test_run_stops_at_first_model_meeting_threshold(self, capsys):
    """Si le premier modèle passe le seuil, la boucle s'arrête."""
    candidates = [
        _make_catalog_model("gemma4:e2b", 1580),
        _make_catalog_model("qwen3:4b",   2865),
    ]
    # Premier modèle : score > seuil balanced
    result_ok = _make_profile_result(tok_s=10.0, score=0.75, model="gemma4:e2b")

    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="GPU_MID")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=candidates)),
        patch("recommender.installer.is_installed_locally", return_value=True),
        patch("benchmark.runner.run", return_value=MagicMock()),
        patch("recommender.profiles.score", return_value=result_ok),
    ):
        cmd_run(_make_args(target="balanced"))

    # Vérifier que bench_run n'a été appelé qu'une seule fois
    # (arrêt après le premier modèle)
    # Note : utiliser un compteur via side_effect si besoin
    out = capsys.readouterr().out
    assert "Target 'balanced' met" in out
    assert "qwen3:4b" not in out   # deuxième candidat non testé
```

### Test 2 — Continue si en dessous du seuil

```python
def test_run_continues_if_below_threshold(self, capsys):
    """Passe au candidat suivant si le premier ne passe pas le seuil."""
    candidates = [
        _make_catalog_model("gemma3:4b", 3300),
        _make_catalog_model("qwen3:4b",  2865),
    ]
    result_ko = _make_profile_result(tok_s=1.0, score=0.20, model="gemma3:4b")
    result_ok = _make_profile_result(tok_s=5.0, score=0.55, model="qwen3:4b")

    call_count = {"n": 0}
    def score_side_effect(*args, **kwargs):
        call_count["n"] += 1
        return result_ko if call_count["n"] == 1 else result_ok

    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="GPU_MID")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=candidates)),
        patch("recommender.installer.is_installed_locally", return_value=True),
        patch("benchmark.runner.run", return_value=MagicMock()),
        patch("recommender.profiles.score", side_effect=score_side_effect),
    ):
        cmd_run(_make_args(target="balanced"))

    out = capsys.readouterr().out
    assert "Trying next" in out
    assert "Target 'balanced' met" in out
```

### Test 3 — dry-run : aucune inférence

```python
def test_run_dry_run_no_inference(self):
    """--dry-run affiche le plan mais ne lance pas bench_run."""
    candidates = [_make_catalog_model("gemma4:e2b", 1580)]
    mock_bench = MagicMock()

    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="GPU_MID")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=candidates)),
        patch("benchmark.runner.run", mock_bench),
    ):
        cmd_run(_make_args(dry_run=True))

    mock_bench.assert_not_called()
```

### Test 4 — auto-pull : pas de confirmation

```python
def test_run_auto_pull_skips_confirmation(self):
    """--auto-pull appelle pull() sans confirmation interactive."""
    candidates = [_make_catalog_model("gemma4:e2b", 1580)]
    result_ok  = _make_profile_result(tok_s=10.0, score=0.80)
    mock_pull  = MagicMock(return_value=True)

    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="GPU_MID")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=candidates)),
        patch("recommender.installer.is_installed_locally", return_value=False),
        patch("recommender.installer.pull", mock_pull),
        patch("benchmark.runner.run", return_value=MagicMock()),
        patch("recommender.profiles.score", return_value=result_ok),
    ):
        cmd_run(_make_args(auto_pull=True))

    mock_pull.assert_called_once_with("gemma4:e2b", ask_confirmation=False)
```

### Test 5 — Aucun candidat → exit propre

```python
def test_run_no_candidates_exits_gracefully(self):
    """Catalogue vide → sys.exit(1) propre."""
    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="GPU_MID")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=[])),
    ):
        with pytest.raises(SystemExit) as exc:
            cmd_run(_make_args())
        assert exc.value.code == 1
```

### Test 6 — Aucun modèle ne passe le seuil → recommande le meilleur

```python
def test_run_no_winner_recommends_best_available(self, capsys):
    """Si aucun modèle ne passe le seuil, recommande le meilleur quand même."""
    candidates = [_make_catalog_model("gemma3:4b", 3300)]
    result_ko  = _make_profile_result(tok_s=1.0, score=0.15, model="gemma3:4b")

    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="GPU_MID")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=candidates)),
        patch("recommender.installer.is_installed_locally", return_value=True),
        patch("benchmark.runner.run", return_value=MagicMock()),
        patch("recommender.profiles.score", return_value=result_ko),
    ):
        cmd_run(_make_args(target="fast"))

    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "No model met" in out
```

### Test 7 — Target "fast" : seuil plus élevé

```python
def test_run_fast_target_rejects_moderate_speed(self, capsys):
    """Target 'fast' rejette un modèle à 5 tok/s (< 8.0)."""
    candidates = [_make_catalog_model("qwen3:4b", 2865)]
    result_moderate = _make_profile_result(tok_s=5.0, score=0.55)

    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="GPU_MID")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=candidates)),
        patch("recommender.installer.is_installed_locally", return_value=True),
        patch("benchmark.runner.run", return_value=MagicMock()),
        patch("recommender.profiles.score", return_value=result_moderate),
    ):
        cmd_run(_make_args(target="fast"))

    out = capsys.readouterr().out
    assert "Trying next" in out or "WARNING" in out
    assert "Target 'fast' met" not in out
```

### Test 8 — Target "quality" : accepte un modèle lent

```python
def test_run_quality_target_accepts_slow_model(self, capsys):
    """Target 'quality' accepte 2.0 tok/s (>= 1.5) si score OK."""
    candidates = [_make_catalog_model("qwen3:8b", 5200, fits_gpu=False)]
    result_slow_ok = _make_profile_result(tok_s=2.0, score=0.35, model="qwen3:8b")

    with (
        patch("detect.hardware.detect", return_value=MagicMock(tier="CPU_HIGH")),
        patch("detect.ollama_check.check", return_value=MagicMock(installed=True, api_reachable=True)),
        patch("detect.models_catalog.fetch", return_value=MagicMock(models=candidates)),
        patch("recommender.installer.is_installed_locally", return_value=True),
        patch("benchmark.runner.run", return_value=MagicMock()),
        patch("recommender.profiles.score", return_value=result_slow_ok),
    ):
        cmd_run(_make_args(target="quality"))

    out = capsys.readouterr().out
    assert "Target 'quality' met" in out
```

---

## Critères de done

- [ ] 8 tests écrits dans `TestCmdRun`
- [ ] `pytest tests/test_cli.py` : 0 régression
- [ ] `pytest` global : 0 régression (195+ passed)
- [ ] Couverture des cas : arrêt OK, continue KO, dry-run, auto-pull, exit vide, no-winner, fast, quality
