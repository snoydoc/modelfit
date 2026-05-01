---
name: Bug report
about: Something is broken or behaving unexpectedly
title: '[BUG] '
labels: bug
assignees: ''
---

## Description

A clear and concise description of the bug.

## Steps to reproduce

```bash
# Exact command you ran
python cli.py ...
```

## Expected behaviour

What you expected to happen.

## Actual behaviour

What actually happened. Include the full error message and traceback.

```
paste full error here
```

## Environment

| | |
|---|---|
| OS | e.g. Windows 11 / Ubuntu 22.04 / macOS 14 |
| Python version | `python --version` |
| Ollama version | `ollama --version` |
| Modelfit version | e.g. 1.0.0 |

## Ollama status at time of bug

```
# Output of:
ollama ps
```

```
# Output of (if GPU-related):
nvidia-smi  OR  rocm-smi
```

## Relevant environment variables

```
# Run in PowerShell (Windows):
$env:OLLAMA_NUM_GPU
$env:CUDA_VISIBLE_DEVICES
$env:OLLAMA_NEW_ENGINE

# Run in bash (Linux/macOS):
echo $OLLAMA_NUM_GPU
echo $CUDA_VISIBLE_DEVICES
```

## Additional context

Any other context (hardware specs, which model was being benchmarked, etc.)
