#!/bin/bash
#SBATCH -J wipt-run-all
#SBATCH -p gpu
#SBATCH -c 4
#SBATCH --mem 128G
#SBATCH -t 120-00:00
#SBATCH -o wipthand_run_all_multi-%j.out
#SBATCH -e wipthand_run_all_multi-%j.err

# Comparative multi-dataset train for all 5 systems.
# Submit from ~/wipt (or any cwd — script cds to WIPTHAND_ROOT):
#   sbatch run_all_multi.sbatch
#
# IMPORTANT: do not put spaces after line-continuation backslashes.

set -euo pipefail

WIPTHAND_ROOT="${WIPTHAND_ROOT:-$HOME/wipt}"
cd "$WIPTHAND_ROOT"

# Prefer project/user venv if present
if [[ -f "$HOME/venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/venv/bin/activate"
elif [[ -f "$WIPTHAND_ROOT/venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$WIPTHAND_ROOT/venv/bin/activate"
fi

# Ensure comparative-study deps (idempotent; quiet if already installed)
python3 -m pip install -q -r "$WIPTHAND_ROOT/codes/requirements.txt"

export PYTHONUNBUFFERED=1
# Load Discord webhook etc. for training milestones (codes/shared/env_loader.py also reads .env)
set -a
[[ -f "$WIPTHAND_ROOT/.env" ]] && . "$WIPTHAND_ROOT/.env"
set +a

echo "host=$(hostname)  cwd=$(pwd)  python=$(command -v python3)"
echo "data_root=$WIPTHAND_ROOT/data/datasets"

srun python3 codes/comparative_study/run_all.py \
  --data_root "$WIPTHAND_ROOT/data/datasets" \
  --output_root "$WIPTHAND_ROOT/codes/comparative_study/runs/multi" \
  --epochs 100 \
  --voting_window 100
