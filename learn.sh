#!/usr/bin/env bash
# Start the Learn-AI interactive curriculum (macOS / Linux / WSL).
#   ./learn.sh            continue where you left off
#   ./learn.sh --list     any learn.py option works (see --help)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' >/dev/null 2>&1; }

PY=""
for cand in .venv/bin/python python3 python; do
    if command -v "$cand" >/dev/null 2>&1 && ok "$cand"; then PY="$cand"; break; fi
done

if [ -z "$PY" ]; then
    echo "Learn-AI needs Python 3.11 or newer."
    echo "Install it from https://www.python.org/downloads/ (or your package manager) and run ./learn.sh again."
    exit 1
fi

export PYTHONUTF8=1
exec "$PY" learn.py "$@"
