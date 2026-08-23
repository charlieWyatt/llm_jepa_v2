#!/bin/bash
# Launch JEPA or MLM-baseline training on the GCP VM (repro/jepa-mlm-probe).
# Run from your Mac; SSHes in, starts training in a tmux session that survives
# disconnect. Reuses the dynamic-gist-tokens scaffold: preempt-checkpoint hook,
# idle auto-stop watchdog, GPU monitor, tee'd logs.
#
# Usage:
#   bash gcp/run.sh jepa                       # JEPA pretraining (390k steps)
#   JEPA_MAX_STEPS=200 bash gcp/run.sh jepa    # short timing run
#   bash gcp/run.sh mlm                        # MLM baseline (390k steps)
#
# Env: VM_NAME (flexi-jepa-train), ZONE (us-central1-a), IDLE_SHUTDOWN_MIN (15),
#      JEPA_MAX_STEPS, LONGFORMER_MLM_MAX_STEPS, HUGGINGFACE_TOKEN, WANDB_API_KEY

set -euo pipefail

[[ -f gcp/.env ]] && source gcp/.env

MODE="${1:?Usage: bash gcp/run.sh <jepa|mlm> [max_steps]}"
VM_NAME="${VM_NAME:-flexi-jepa-train}"
ZONE="${ZONE:-us-central1-a}"
IDLE_SHUTDOWN_MIN="${IDLE_SHUTDOWN_MIN:-15}"
HUGGINGFACE_TOKEN="${HUGGINGFACE_TOKEN:-}"
WANDB_API_KEY="${WANDB_API_KEY:-${WANDB_TOKEN:-}}"

# Optional step overrides passed through as env to the trainer's config.
JEPA_MAX_STEPS="${JEPA_MAX_STEPS:-}"
# Predictor selection (repair run F-ch5): per_position = I-JEPA-style
# per-position predictor (commit c35683f); default simple = original run.
JEPA_PREDICTOR="${JEPA_PREDICTOR:-}"
LONGFORMER_MLM_MAX_STEPS="${LONGFORMER_MLM_MAX_STEPS:-}"

case "$MODE" in
    jepa)
        SCRIPT="train_accelerate.py"
        STEP_ENV="${JEPA_MAX_STEPS:+JEPA_MAX_STEPS=$JEPA_MAX_STEPS}"
        ;;
    mlm)
        SCRIPT="train_longformer.py"
        STEP_ENV="${LONGFORMER_MLM_MAX_STEPS:+LONGFORMER_MLM_MAX_STEPS=$LONGFORMER_MLM_MAX_STEPS}"
        ;;
    *)
        echo "MODE must be 'jepa' or 'mlm'"; exit 1 ;;
esac

echo "============================================================"
echo "TRAINING: $MODE  (script: $SCRIPT)  on $VM_NAME"
echo "  step override: ${STEP_ENV:-<config default 390000>}"
echo "============================================================"

# accelerate launch with a single process (VM has 1 A100; original Gadi run used
# --num_processes=4 across 4 GPUs — noted in the reproduction log).
TRAIN_CMD="accelerate launch --num_processes=1 $SCRIPT"

read -r -d '' REMOTE_SCRIPT <<EOFSCRIPT || true
export PATH=\$HOME/.local/bin:\$PATH
export PYTHONPATH=\$HOME/llm_jepa_v2
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HUGGING_FACE_HUB_TOKEN=${HUGGINGFACE_TOKEN}
export WANDB_API_KEY=${WANDB_API_KEY}
export WANDB_MODE=online
${STEP_ENV:+export ${STEP_ENV}}
${JEPA_PREDICTOR:+export JEPA_PREDICTOR=${JEPA_PREDICTOR}}
cd ~/llm_jepa_v2

LOGFILE=~/train_${MODE}_\$(date +%Y%m%d_%H%M%S).log
GPU_LOGFILE=~/gpu_stats_${MODE}_\$(date +%Y%m%d_%H%M%S).log

tmux kill-session -t train 2>/dev/null || true
tmux kill-session -t gpu-monitor 2>/dev/null || true

# Forward SIGTERM to the trainer on preemption/shutdown so a checkpoint is saved.
sudo tee /etc/systemd/system/preempt-checkpoint.service > /dev/null <<'SYSTEMD_EOF'
[Unit]
Description=Forward SIGTERM to training process on shutdown/preemption
DefaultDependencies=no
Before=shutdown.target reboot.target halt.target
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStop=/bin/bash -c 'PID=\$(pgrep -f "train_accelerate\\|train_longformer" | head -1); if [ -n "\$PID" ]; then echo "[preempt] SIGTERM to \$PID" >> /tmp/preempt.log; kill -TERM \$PID; sleep 25; fi'
[Install]
WantedBy=multi-user.target
SYSTEMD_EOF
sudo systemctl daemon-reload
sudo systemctl enable --now preempt-checkpoint.service 2>/dev/null

# Idle auto-stop: power off after IDLE_SHUTDOWN_MIN minutes with no trainer and
# no SSH login (a stopped VM bills only its disk).
if [ "${IDLE_SHUTDOWN_MIN}" -gt 0 ]; then
sudo tee /usr/local/bin/jepa-idle-watchdog.sh > /dev/null <<'WATCHDOG_EOF'
#!/bin/bash
STATE=/tmp/jepa_idle_minutes
busy=0
pgrep -f "train_accelerate|train_longformer" >/dev/null 2>&1 && busy=1
[ -n "\$(who 2>/dev/null)" ] && busy=1
if [ "\$busy" = "1" ]; then echo 0 > \$STATE; exit 0; fi
n=\$(cat \$STATE 2>/dev/null || echo 0); n=\$((n + 1)); echo \$n > \$STATE
if [ "\$n" -ge ${IDLE_SHUTDOWN_MIN} ]; then logger "jepa-idle-watchdog: idle \${n} min, shutting down"; /sbin/shutdown -h now; fi
WATCHDOG_EOF
sudo chmod +x /usr/local/bin/jepa-idle-watchdog.sh
sudo tee /etc/systemd/system/jepa-idle-watchdog.service > /dev/null <<'WATCHDOG_SVC_EOF'
[Unit]
Description=Auto-stop VM when idle
After=multi-user.target
[Service]
ExecStart=/bin/bash -c 'while true; do /usr/local/bin/jepa-idle-watchdog.sh; sleep 60; done'
Restart=always
[Install]
WantedBy=multi-user.target
WATCHDOG_SVC_EOF
sudo systemctl daemon-reload
sudo systemctl enable --now jepa-idle-watchdog.service 2>/dev/null
echo "Idle watchdog: VM stops after ${IDLE_SHUTDOWN_MIN} min without training/login"
fi

tmux new-session -d -s gpu-monitor "while true; do echo '--- '\\\$(date '+%H:%M:%S')' ---' >> \${GPU_LOGFILE}; nvidia-smi >> \${GPU_LOGFILE} 2>&1; sleep 30; done"

tmux new-session -d -s train "export PATH=\\\$HOME/.local/bin:\\\$PATH; export PYTHONPATH=\\\$HOME/llm_jepa_v2; export PYTHONUNBUFFERED=1; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; export HUGGING_FACE_HUB_TOKEN=${HUGGINGFACE_TOKEN}; export WANDB_API_KEY=${WANDB_API_KEY}; export WANDB_MODE=online; ${STEP_ENV:+export ${STEP_ENV};} ${JEPA_PREDICTOR:+export JEPA_PREDICTOR=${JEPA_PREDICTOR};} cd ~/llm_jepa_v2; nvidia-smi >> \${LOGFILE}; ${TRAIN_CMD} 2>&1 | tee -a \${LOGFILE}; echo EXIT_CODE=\\\${PIPESTATUS[0]} >> \${LOGFILE}; tmux kill-session -t gpu-monitor 2>/dev/null"

echo "Training launched in tmux session: train"
echo "Log file: \$LOGFILE"
echo ""
echo "--- initial output (waiting 15s) ---"
sleep 15
tail -25 \$LOGFILE 2>/dev/null || echo "(no output yet)"
EOFSCRIPT

gcloud compute ssh "$VM_NAME" --zone="$ZONE" --command="$REMOTE_SCRIPT"
