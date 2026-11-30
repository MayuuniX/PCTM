#!/bin/bash
D="$HOME/.local/share/pc-truth-training"
cd "$D/src" || exit 1

while true; do
    if [ -f "$D/stop" ]; then
        echo "[$(date '+%T')] Stop file found. Pausing..."
        sleep 60
        continue
    fi

    # Backup before starting a new shard
    if [ -f "$D/grobe.lora" ]; then
        cp "$D/grobe.lora" "$D/grobe.lora.auto-$(date +%s)"
    fi
    if [ -f "$D/train.ckpt" ]; then
        cp "$D/train.ckpt" "$D/train.ckpt.auto-$(date +%s)"
    fi

    echo "[$(date '+%T')] Starting grobe_trainer.py (PyTorch) from checkpoint..."
    ./run-grobe-torch.sh >> /var/log/namek.log 2>&1
    
    # Keep only last 10 auto-backups to save disk
    ls -t "$D"/grobe.lora.auto-* 2>/dev/null | tail -n +11 | xargs -r rm
    ls -t "$D"/train.ckpt.auto-* 2>/dev/null | tail -n +11 | xargs -r rm
    
    sleep 5
done
