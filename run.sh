#!/usr/bin/env bash
# run.sh -- Modelfit launcher for Linux / macOS
# Usage: ./run.sh [novice|expert|single|report|contribute]
# Example: ./run.sh single --model qwen3:4b --preset coding

set -euo pipefail

COMMAND="${1:-novice}"
shift || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Check Python 3.11+
PY=""
for candidate in python3 python; do
    if command -v "$candidate" &>/dev/null; then
        ver=$("$candidate" -c "import sys; print(sys.version_info[:2])" 2>/dev/null || echo "")
        if echo "$ver" | grep -qE "\(3, 1[1-9]\)|\(3, [2-9][0-9]\)"; then
            PY="$candidate"; break
        fi
    fi
done

if [ -z "$PY" ]; then
    echo "ERROR: Python 3.11+ not found in PATH."
    echo "Install via: sudo apt install python3.11  or  brew install python@3.11"
    exit 1
fi

# Check Ollama
if ! command -v ollama &>/dev/null; then
    echo "ERROR: Ollama not found in PATH."
    echo "Install from: https://ollama.com/download"
    exit 1
fi

cd "$SCRIPT_DIR"

echo "Modelfit -- $COMMAND"
"$PY" cli.py "$COMMAND" "$@"
