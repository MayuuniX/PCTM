#!/bin/bash
set -e
D="$HOME/.local/share/pc-truth-training"
VENV="$HOME/train_env"
if [ ! -f "$VENV/bin/activate" ]; then
    echo "ERROR: venv not found at $VENV" >&2; exit 1
fi
. "$VENV/bin/activate"
exec python3 "$D/src/grobe_trainer.py"
