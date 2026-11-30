#!/bin/bash
D="$HOME/.local/share/pc-truth-training"
cd "$D/src" || exit 1

# HARD limit threads — 2 cores → 2 threads, no oversubscription
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export PT_VOCAB="/home/mayuu/models/smollm2-135m/vocab.json"

while true; do
    if [ -f "$D/stop" ]; then
        echo "[$(date '+%T')] stop file — pausing 60s"
        sleep 60
        continue
    fi
    [ -f "$D/grobe.lora" ] && cp "$D/grobe.lora" "$D/grobe.lora.auto-$(date +%s)"
    [ -f "$D/train.ckpt" ] && cp "$D/train.ckpt" "$D/train.ckpt.auto-$(date +%s)"
    ls -t "$D"/grobe.lora.auto-* 2>/dev/null | tail -n +11 | xargs -r rm
    ls -t "$D"/train.ckpt.auto-* 2>/dev/null | tail -n +11 | xargs -r rm
    echo "[$(date '+%T')] starting grobe_trainer.py (threads=$OMP_NUM_THREADS)"
    . "$HOME/train_env/bin/activate"
    python3 grobe_trainer.py >> "$D/namek.log" 2>&1
    echo "[$(date '+%T')] exited, restart in 5s"
    sleep 5
done
