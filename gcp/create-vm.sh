#!/bin/bash
# Create a GCP VM for LoRA training.
#
# Usage:
#   bash gcp/create-vm.sh                    # spot, auto-deletes after 16 hours
#   bash gcp/create-vm.sh --on-demand        # on-demand (reliable, 3x more expensive)
#   MAX_HOURS=24 bash gcp/create-vm.sh       # spot, auto-deletes after 24 hours
#
# Costs:
#   Spot:      ~$1.93/hr (~$46/day)
#   On-demand: ~$3.67/hr (~$88/day)

set -euo pipefail

PROJECT="${PROJECT:-llm-jepa}"
VM_NAME="${VM_NAME:-flexi-lora-train}"
ZONE="${ZONE:-us-central1-a}"
MACHINE_TYPE="${MACHINE_TYPE:-a2-ultragpu-1g}"  # 1x A100 80GB
DISK_SIZE="${DISK_SIZE:-200GB}"
MAX_HOURS="${MAX_HOURS:-48}"  # Auto-shutdown after this many hours (48h = 2 days)
GITHUB_TOKEN="${GITHUB_TOKEN:-}"  # GitHub PAT for private repos

# Set project
gcloud config set project "$PROJECT" --quiet

# Default to spot unless --on-demand is passed
# Catalog-checked 2026-07 (us-central1, a2-highgpu-1g): GPU 1.54 + 12 vCPU
# 0.20 + 85GiB RAM 0.19 spot. Spot rates float — re-check before trusting.
PROVISIONING="SPOT"
HOURLY_RATE="1.93"
if [[ "${1:-}" == "--on-demand" ]]; then
    PROVISIONING="STANDARD"
    HOURLY_RATE="3.67"
    echo "Using on-demand pricing (~\$${HOURLY_RATE}/hr)"
else
    echo "Using spot pricing (~\$${HOURLY_RATE}/hr) — VM may be preempted"
fi

MAX_SECONDS=$((MAX_HOURS * 3600))

echo "Creating VM: $VM_NAME in $ZONE"
echo "Machine type: $MACHINE_TYPE"
echo "Auto-shutdown: after ${MAX_HOURS} hours (safety limit)"
echo ""

# Build startup script that auto-provisions everything
STARTUP_SCRIPT="#!/bin/bash
set -e

# Auto-shutdown safety net
echo 'VM will auto-shutdown in ${MAX_HOURS} hours' | tee /var/log/auto-shutdown.log
nohup bash -c 'sleep ${MAX_SECONDS} && echo Auto-shutdown triggered >> /var/log/auto-shutdown.log && shutdown -h now' &>/dev/null &

# Add .local/bin to PATH for all users
echo 'export PATH=\$HOME/.local/bin:\$PATH' >> /etc/profile.d/local-bin.sh
"

gcloud compute instances create "$VM_NAME" \
    --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --boot-disk-size="$DISK_SIZE" \
    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
    --image-project=deeplearning-platform-release \
    --maintenance-policy=TERMINATE \
    --provisioning-model="$PROVISIONING" \
    --scopes=cloud-platform \
    --metadata=startup-script="$STARTUP_SCRIPT"

echo ""
echo "============================================================"
echo "VM created! Waiting 30s for boot..."
echo "============================================================"
sleep 30

echo ""
echo "============================================================"
echo "VM ready!"
echo "============================================================"
echo "Auto-shutdown in ${MAX_HOURS} hours (max cost: ~\$$(echo "${MAX_HOURS} * ${HOURLY_RATE}" | bc))"
echo ""
echo "Next: bash gcp/setup-vm.sh"
echo ""
echo "IMPORTANT: Delete when done to stop billing:"
echo "  bash gcp/delete-vm.sh"
echo ""
