# Sprint S02 — `is_installed_locally()` dans `installer.py`

## Objectif

Ajouter une fonction qui vérifie si un modèle est déjà installé localement
via `ollama list`, sans lancer de pull.

La boucle adaptative de `cmd_run` en a besoin pour décider :
- modèle déjà là → bench directement
- modèle absent → proposer le pull d'abord

---

## Fichier modifié

`recommender/installer.py`

---

## Aucun fichier existant cassé

On ajoute une fonction publique. Rien d'existant ne change.

---

## Implémentation

```python
def is_installed_locally(model_name: str) -> bool:
    """
    Return True if model_name is already installed in the local Ollama store.

    Uses 'ollama list' output. Strips tag for comparison if needed:
      "qwen3:4b" matches "qwen3:4b" in the list.
      "qwen3"    matches "qwen3:latest" (Ollama default tag).

    Returns False on any subprocess error (Ollama not running, etc.).
    """
    import subprocess
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return False

        # Normalise: "qwen3" → "qwen3:latest"
        name = model_name if ":" in model_name else f"{model_name}:latest"

        for line in result.stdout.splitlines()[1:]:   # skip header
            parts = line.split()
            if parts and parts[0].lower() == name.lower():
                return True
        return False

    except Exception:
        return False
```

---

## Tests à écrire

Fichier : `tests/test_recommender.py`
Classe : `TestIsInstalledLocally`

Tous les tests mockent `subprocess.run` — aucun appel Ollama réel.

```
test_model_found_with_tag          → True  ("qwen3:4b" dans la liste)
test_model_not_found               → False ("phi4:latest" absent)
test_model_without_tag_matches_latest → True ("qwen3" → cherche "qwen3:latest")
test_model_name_case_insensitive   → True  ("Qwen3:4b" == "qwen3:4b")
test_ollama_list_fails_returns_false → False (returncode=1)
test_subprocess_exception_returns_false → False (TimeoutExpired)
```

### Pattern de test (exemple)

```python
from unittest.mock import patch, MagicMock

OLLAMA_LIST_OUTPUT = """NAME                    ID              SIZE    MODIFIED
qwen3:4b                abc123          2.5 GB  2 hours ago
gemma4:e2b              def456          1.6 GB  3 days ago
"""

def test_model_found_with_tag():
    mock = MagicMock()
    mock.returncode = 0
    mock.stdout = OLLAMA_LIST_OUTPUT
    with patch("subprocess.run", return_value=mock):
        assert is_installed_locally("qwen3:4b") is True

def test_model_not_found():
    mock = MagicMock()
    mock.returncode = 0
    mock.stdout = OLLAMA_LIST_OUTPUT
    with patch("subprocess.run", return_value=mock):
        assert is_installed_locally("phi4:latest") is False

def test_subprocess_exception_returns_false():
    import subprocess
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("ollama", 10)):
        assert is_installed_locally("qwen3:4b") is False
```

---

## Critères de done

- [ ] `is_installed_locally()` ajoutée dans `installer.py`
- [ ] 6 tests écrits et passants dans `TestIsInstalledLocally`
- [ ] `pytest tests/test_recommender.py` : 0 régression
- [ ] `pytest` global : 0 régression (195+ passed)
