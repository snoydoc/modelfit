# Sprint S03 — `mode="run"` dans `models_catalog.py`

## Objectif

Ajouter un mode de tri adapté à la boucle de sélection de `modelfit run` :
- **VRAM croissante** dans le tier GPU (commence par le plus léger, moins risqué)
- **RAM croissante** dans le tier CPU
- **Cap strict** : 8 modèles GPU + 4 modèles CPU (pas 20 flat comme novice)

Aujourd'hui `filter_for_hardware()` trie par popularité (`pull_count` desc).
Ce tri est bon pour `novice` (montre les modèles connus en premier),
mais mauvais pour `run` (risque de commencer par un modèle trop lourd).

---

## Fichier modifié

`detect/models_catalog.py`

---

## Ce qui ne change pas

- Mode `"novice"` : comportement identique (tri popularité, cap 20)
- Mode `"expert"` : comportement identique (tri popularité, pas de cap)
- `_parse_model()`, `_estimate_vram()`, cache — rien ne change

---

## Implémentation

### 1. Ajouter la constante de cap

```python
MAX_RUN_GPU_CANDIDATES = 8    # cap GPU tier pour mode "run"
MAX_RUN_CPU_CANDIDATES = 4    # cap CPU tier pour mode "run"
```

### 2. Modifier `filter_for_hardware()` — ajouter le bloc `mode == "run"`

Dans la fonction existante, après le bloc `if mode == "novice": result = result[:MAX_NOVICE_CANDIDATES]`,
ajouter :

```python
if mode == "run":
    # Séparer GPU et CPU
    gpu_candidates = [m for m in result if m.fits_gpu]
    cpu_candidates = [m for m in result if m.fits_cpu and not m.fits_gpu]

    # Trier par VRAM/RAM croissante : commence par le plus léger
    # Raison : moins de risque OOM, plus rapide à bencher, s'arrête tôt si suffisant
    gpu_candidates.sort(key=lambda m: m.estimated_vram_mb)
    cpu_candidates.sort(key=lambda m: m.estimated_ram_mb)

    # Cap par tier
    result = gpu_candidates[:MAX_RUN_GPU_CANDIDATES] + \
             cpu_candidates[:MAX_RUN_CPU_CANDIDATES]
```

### 3. Exposer dans `fetch()` — aucun changement nécessaire

`fetch()` passe déjà `mode` à `filter_for_hardware()`.
Appeler `fetch(profile=profile, mode="run")` suffira.

---

## Comportement attendu

Pour un profil GPU_MID (4 GB VRAM) avec le catalogue standard :

```
Mode "novice" → tri popularité, max 20 :
  [GPU] gemma4:e2b        1580 MB  ← populaire mais pas le plus léger
  [GPU] qwen3:4b          2865 MB
  [GPU] llama3.2:3b       2000 MB
  ...

Mode "run" → tri VRAM croissante, max 8 GPU + 4 CPU :
  [GPU] gemma4:e2b        1580 MB  ← plus léger en premier ✓
  [GPU] qwen2.5-coder:3b  2000 MB
  [GPU] qwen3:4b          2865 MB
  [GPU] gemma3:4b         3300 MB
  [GPU] phi4-mini         3100 MB
  ...
  [CPU] qwen3:8b          5200 MB  ← CPU tier, RAM croissante
  [CPU] deepseek-r1:8b    5200 MB
  ...
```

---

## Tests à écrire

Fichier : `tests/test_detect.py`
Classe : `TestCatalogRunMode`

```
test_run_mode_sorts_gpu_by_vram_ascending
test_run_mode_sorts_cpu_by_ram_ascending
test_run_mode_caps_at_8_gpu
test_run_mode_caps_at_4_cpu
test_run_mode_gpu_before_cpu
test_novice_mode_unchanged_sort_by_pull_count
```

### Pattern de test (exemple)

```python
def _make_candidates(vram_list: list[int], fits_gpu: bool = True) -> list[ModelCandidate]:
    return [
        ModelCandidate(
            name=f"model:{v}mb", family="test", param_size="4b",
            estimated_vram_mb=v, estimated_ram_mb=v * 2,
            fits_gpu=fits_gpu, fits_cpu=not fits_gpu,
            pull_count=1000 - v,  # popularité inversement proportionnelle à VRAM
        )
        for v in vram_list
    ]

def test_run_mode_sorts_gpu_by_vram_ascending():
    candidates = _make_candidates([3000, 1500, 2000])
    # On appelle filter_for_hardware avec un profil mocké
    # Le résultat GPU doit être trié : 1500, 2000, 3000
    result = filter_for_hardware(candidates, profile=mock_profile, mode="run")
    gpu_results = [m for m in result if m.fits_gpu]
    vrams = [m.estimated_vram_mb for m in gpu_results]
    assert vrams == sorted(vrams)

def test_run_mode_caps_at_8_gpu():
    candidates = _make_candidates([1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800])
    result = filter_for_hardware(candidates, profile=mock_profile, mode="run")
    gpu_results = [m for m in result if m.fits_gpu]
    assert len(gpu_results) <= 8
```

---

## Critères de done

- [ ] `MAX_RUN_GPU_CANDIDATES = 8` et `MAX_RUN_CPU_CANDIDATES = 4` ajoutés
- [ ] Bloc `mode == "run"` dans `filter_for_hardware()`
- [ ] Mode `"novice"` : comportement inchangé (test de non-régression)
- [ ] 6 tests écrits et passants dans `TestCatalogRunMode`
- [ ] `pytest tests/test_detect.py` : 0 régression
- [ ] `pytest` global : 0 régression (195+ passed)
