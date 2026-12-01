#!/usr/bin/env bash
# Assemble the static website in _site/: the web interface plus the firnmodel
# package (single copy of the simulation code, loaded into Pyodide by worker.js).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf _site
mkdir -p _site/firnmodel
cp web/index.html web/main.js web/worker.js web/style.css web/bridge.py _site/
cp firnmodel/*.py _site/firnmodel/
# list of module files for the worker to load
python3 - <<'PY'
import json, pathlib
files = sorted(p.name for p in pathlib.Path("_site/firnmodel").glob("*.py"))
pathlib.Path("_site/firnmodel/manifest.json").write_text(json.dumps(files))
PY
# unique id per build: cache-busts main.js, style.css and worker.js
BUILD_ID="${GITHUB_SHA:-$(date +%s)}"
BUILD_ID="${BUILD_ID:0:12}"
sed -i "s/__BUILD__/${BUILD_ID}/g" _site/index.html _site/main.js
touch _site/.nojekyll
echo "Built _site/ ($(ls _site/firnmodel | wc -l) model files)"
