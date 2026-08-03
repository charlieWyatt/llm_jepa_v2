#!/bin/bash
# Set up the GCP VM for the JEPA / MLM reproduction (repro/jepa-mlm-probe).
# Run from your LOCAL machine; it SSHes in. Mirrors dynamic-gist-tokens/gcp
# conventions (clone -> pip --user -> download data -> verify).
#
# Usage:
#   GITHUB_TOKEN=ghp_xxx bash gcp/setup-vm.sh                 # full setup
#   DOLMA_MAX_DOCS=2000 bash gcp/setup-vm.sh                  # tiny sample (timing)
#
# Env:
#   VM_NAME (flexi-jepa-train), ZONE (us-central1-a)
#   GITHUB_TOKEN   PAT for the private llm_jepa_v2 repo
#   REPO_BRANCH    branch to check out (repro/jepa-mlm-probe)
#   DOLMA_MAX_DOCS documents to download (2000 = timing; 800000 = full run)

set -euo pipefail

[[ -f gcp/.env ]] && source gcp/.env

VM_NAME="${VM_NAME:-flexi-jepa-train}"
ZONE="${ZONE:-us-central1-a}"
GITHUB_TOKEN="${GITHUB_TOKEN:-}"
REPO_BRANCH="${REPO_BRANCH:-repro/jepa-mlm-probe}"
DOLMA_MAX_DOCS="${DOLMA_MAX_DOCS:-2000}"

run_on_vm() { gcloud compute ssh "$VM_NAME" --zone="$ZONE" --command="$1"; }

if [ -n "$GITHUB_TOKEN" ]; then
    REPO_URL="https://${GITHUB_TOKEN}@github.com/charlieWyatt/llm_jepa_v2.git"
else
    REPO_URL="https://github.com/charlieWyatt/llm_jepa_v2.git"
fi

echo "============================================================"
echo "Setting up VM: $VM_NAME   (branch: $REPO_BRANCH)"
echo "============================================================"

echo ""
echo "[1/4] Cloning repository..."
run_on_vm "
    export PATH=\$HOME/.local/bin:\$PATH
    if [ -d ~/llm_jepa_v2 ]; then
        cd ~/llm_jepa_v2
        git remote set-url origin $REPO_URL
        git fetch origin $REPO_BRANCH
        git checkout $REPO_BRANCH
        git pull origin $REPO_BRANCH
    else
        git clone --branch $REPO_BRANCH $REPO_URL ~/llm_jepa_v2
    fi
    cd ~/llm_jepa_v2 && git log --oneline -1
"

echo ""
echo "[2/4] Installing Python dependencies..."
# torch ships on the deep-learning image. deepspeed is NOT installed: the
# trainer builds Accelerator() without a DeepSpeedPlugin (single-GPU), so it is
# not needed and its build is slow/finicky. torchaudio purge matches the sibling
# repo (transformers eagerly imports it and the image ABI mismatches).
run_on_vm "
    export PATH=\$HOME/.local/bin:\$PATH
    sudo pip uninstall -y torchaudio 2>/dev/null || true
    pip install --user -q 'transformers>=4.53,<4.60' 'datasets>=3.6,<4' accelerate scikit-learn wandb python-dotenv tqdm
    grep -q 'local/bin' ~/.bashrc 2>/dev/null || echo 'export PATH=\$HOME/.local/bin:\$PATH' >> ~/.bashrc
    grep -q 'PYTHONPATH' ~/.bashrc 2>/dev/null || echo 'export PYTHONPATH=\$HOME/llm_jepa_v2:\$PYTHONPATH' >> ~/.bashrc
"

echo ""
echo "[3/4] Downloading Dolma sample (${DOLMA_MAX_DOCS} docs)..."
run_on_vm "
    export PATH=\$HOME/.local/bin:\$PATH
    cd ~/llm_jepa_v2
    python3 scripts/download_dolma_sample.py --output-dir ~/data/dolma_sample/json --max-docs ${DOLMA_MAX_DOCS}
"

echo ""
echo "[4/4] Verifying setup..."
run_on_vm "
    export PATH=\$HOME/.local/bin:\$PATH
    echo 'Python: '\$(python3 --version)
    echo 'Accelerate: '\$(accelerate --version 2>/dev/null || echo 'NOT FOUND')
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo '  No GPU found'
    echo 'Dolma files:'; ls -la ~/data/dolma_sample/json | head
    echo 'Repo: '\$(cd ~/llm_jepa_v2 && git log --oneline -1)
"

echo ""
echo "Setup complete. Next: bash gcp/run.sh jepa   (or: bash gcp/run.sh mlm)"
