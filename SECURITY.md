## Security Policy

### Supported versions

| Version | Supported |
|---|---|
| 1.x | Yes |

### Reporting a vulnerability

If you discover a security vulnerability, please **do not** open a public issue.

Instead, describe the vulnerability in a private message to the maintainers
via GitHub's [private vulnerability reporting](../../security/advisories/new) feature.

We will respond within 72 hours and work with you to resolve the issue
before any public disclosure.

### Scope

Modelfit runs entirely locally — it has no server, no authentication,
and no user data transmitted to external services except:

- `ollama.com/api/models` — fetching the model catalog (GET request, no personal data)

All benchmark results are stored locally in `~/.modelfit/` and `results/local/`.
Community profiles submitted via `modelfit contribute` contain only hardware
specifications and benchmark numbers — no personal information.
