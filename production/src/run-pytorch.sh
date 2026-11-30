#!/bin/bash
set -e
D="$HOME/.local/share/pc-truth-training"
VENV="$HOME/train_env"
if [ ! -f "$VENV/bin/activate" ]; then
    echo "[run-pytorch] ERROR: venv not found at $VENV" >&2
    exit 1
fi
. "$VENV/bin/activate"
python3 -c "import torch" 2>/dev/null || {
    echo "[run-pytorch] ERROR: torch not importable from $VENV" >&2
    exit 1
}
export PT_MODEL="$HOME/models/smollm2-135m"
export PT_CKPT_IN="$D/train.ckpt"
export PT_CKPT_OUT="$D/train.ckpt"
export PT_PROGRESS="$D/pytorch_progress.txt"
export PT_STOP_FILE="$D/stop"
export PT_SEQ_LEN=512
export PT_ACCUM=32
export PT_THREADS=2
export PT_LR=0.0002
SHARD=$(grep -oP 'shard=\K[0-9]+' "$D/train.ckpt" 2>/dev/null || echo 0)
OFF=$(grep -oP 'off=\K[0-9]+' "$D/train.ckpt" 2>/dev/null || echo 0)
STEP=$(grep -oP 'step=\K[0-9]+' "$D/train.ckpt" 2>/dev/null || echo 0)
export PT_GLOBAL_STEP=$STEP
export PT_RECORD_CURSOR=$OFF
SHARD_FILE=$(ls "$D/shards/gold/" 2>/dev/null | sort | sed -n "$((SHARD+1))p")
if [ -z "$SHARD_FILE" ]; then
    echo "[run-pytorch] No shards available (index $SHARD)" >&2
    exit 0
fi
export PT_CHUNK="$D/shards/gold/$SHARD_FILE"
echo "[$(date '+%T')] PyTorch CPU trainer — shard $SHARD ($SHARD_FILE), step $STEP"
exec python3 "$D/src/trainer.py"
