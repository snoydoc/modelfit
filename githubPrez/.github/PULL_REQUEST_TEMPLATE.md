## Summary

<!-- One sentence: what does this PR do? -->

## Type of change

- [ ] `feat` — new feature
- [ ] `fix` — bug fix
- [ ] `test` — adding or fixing tests
- [ ] `docs` — documentation only
- [ ] `refactor` — no behaviour change
- [ ] `chore` — tooling, CI, dependencies
- [ ] `community` — new hardware profile in `results/community/`

## What changed and why

<!-- Explain the *why*, not just the *what*. -->

## Testing

```bash
pytest tests/ -v
# All 188 tests must pass
```

- [ ] All 188 existing tests pass
- [ ] New tests added for new behaviour
- [ ] `_gpu_snap()` mocks use 4 values `(vram_used, vram_total, gpu_util, temp_c)`
- [ ] `_ram_free_mb` is mocked in any test calling `run()` directly

## Checklist

- [ ] No new **mandatory** external dependencies (`detect/` and `recommender/` stay stdlib-only)
- [ ] New public functions have docstrings
- [ ] `.ps1` / `.bat` files contain ASCII only (no accented characters)
- [ ] Invariants respected:
  - [ ] No system environment variable modifications
  - [ ] No model pull without explicit `o/N` confirmation
  - [ ] No silent network requests
  - [ ] No writes outside `~/.modelfit/` and `results/local/`
- [ ] PR title follows format: `type: short description`

## Related issues

Closes #
