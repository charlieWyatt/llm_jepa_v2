#!/bin/bash
# Full Chapter-5 eval pipeline (repro/jepa-mlm-probe), run detached ON the VM.
# Trains the MLM baseline, linear-probes both encoders on IMDB/GLUE/LongBench,
# computes collapse health metrics, bundles results to GCS, then powers the VM
# off so a spot instance stops billing when the whole job finishes.
#
# Fairness: the JEPA run was 20k micro-batches = 5k optimizer steps = 40k docs
# (effective batch 8). HF Trainer counts OPTIMIZER steps, so the MLM baseline is
# matched at 5k steps (also 40k docs, effective batch 8) - NOT 20k.
#
# Launch (from the VM, detached):
#   tmux new-session -d -s fulleval "bash ~/llm_jepa_v2/scripts/run_full_eval.sh > ~/full_eval.log 2>&1"

set -x
export PATH=$HOME/.local/bin:$PATH
export PYTHONPATH=$HOME/llm_jepa_v2
export WANDB_MODE=online
export WANDB_PROJECT=llm_jepa_training
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ~/llm_jepa_v2
mkdir -p ~/eval_results

JEPA_CKPT="$HOME/checkpoints/jepa/patch_size_2/checkpoint_final.pt"
MLM_DIR="${LONGFORMER_MLM_FINAL_DIR:-$HOME/checkpoints/longformer_mlm_final}"

echo "### [1/6] MLM baseline training (5k optimizer steps = 40k docs, matches JEPA)"
LONGFORMER_MLM_MAX_STEPS="${LONGFORMER_MLM_MAX_STEPS:-5000}" python3 train_longformer.py

echo "### [2/6] JEPA probes (IMDB + GLUE + LongBench)"
python3 imdb_evaluate.py --model-type jepa --checkpoint "$JEPA_CKPT" --output-dir ~/eval_results
python3 scripts/publish_results_to_wandb.py || true
python3 eval_suite_main.py --model-type jepa --checkpoint "$JEPA_CKPT" --output-dir ~/eval_results --eval-suite both --output-name jepa
python3 scripts/publish_results_to_wandb.py || true

echo "### [3/6] MLM probes (IMDB + GLUE + LongBench)"
python3 imdb_evaluate.py --model-type longformer --checkpoint "$MLM_DIR" --output-dir ~/eval_results
python3 scripts/publish_results_to_wandb.py || true
python3 eval_suite_main.py --model-type longformer --checkpoint "$MLM_DIR" --output-dir ~/eval_results --eval-suite both --output-name mlm
python3 scripts/publish_results_to_wandb.py || true

echo "### [4/6] Collapse health metrics (JEPA vs MLM)"
python3 jepa_health_metrics.py --model-type jepa --checkpoint "$JEPA_CKPT" --output ~/eval_results/health_metrics.json
python3 jepa_health_metrics.py --model-type longformer --checkpoint "$MLM_DIR" --output ~/eval_results/health_metrics.json
python3 scripts/publish_results_to_wandb.py || true

echo "### [5/6] Bundle results to GCS (survive VM deletion)"
STAMP=$(date +%Y%m%d_%H%M%S)
gsutil -m cp -r ~/eval_results "gs://gistpool-data/jepa_ch5_eval_${STAMP}/" || echo "WARN: gsutil copy failed"

echo "### [6/6] DONE - powering off"
echo "ALL_DONE=$?"
sudo shutdown -h now
