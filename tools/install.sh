#!/bin/sh
set -e

TOOLS_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON_BIN=$(command -v python3 || command -v python)

cd "$TOOLS_DIR"

"$PYTHON_BIN" -m pip uninstall pythinker -y || true
rm -rf dist/*
"$PYTHON_BIN" setup.py sdist
"$PYTHON_BIN" -m pip install dist/pythinker*.tar.gz

"$PYTHON_BIN" -I -c "import tpacker; print('installed pythinker import OK:', tpacker.__file__)"
