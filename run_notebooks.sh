#!/bin/bash
# Runs all notebooks in order (01 -> 06) and saves the outputs inside the notebooks.
# Usage:  bash run_notebooks.sh        (log: run_notebooks.log)
cd "$(dirname "$0")"
source .venv/bin/activate
python -c "import nbconvert" 2>/dev/null || uv pip install nbconvert || python -m pip install nbconvert
for nb in notebooks/0*.ipynb; do
  echo "=== $(date +%H:%M:%S) running $nb"
  caffeinate -i jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb" || { echo "FAILED: $nb"; exit 1; }
done
echo "=== $(date +%H:%M:%S) ALL DONE"
