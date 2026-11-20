#!/bin/bash
# One-time setup on Ubuntu or Raspberry Pi OS (64-bit): venv, deps, models, smoke test.
# Run from inside this folder:  bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

if ! python3 -m venv --help >/dev/null 2>&1 || ! command -v curl >/dev/null; then
    sudo apt-get update && sudo apt-get install -y python3-venv curl
fi
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt -q
.venv/bin/python -c "import onnxruntime as o, numpy, PIL; print('onnxruntime', o.__version__, '| numpy', numpy.__version__, '| pillow', PIL.__version__)"

bash fetch_models.sh

echo "--- smoke test"
.venv/bin/python sparrow_infer.py test_images --out results
