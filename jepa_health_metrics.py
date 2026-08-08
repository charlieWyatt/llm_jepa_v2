#!/usr/bin/env python3
"""Representation-collapse health metrics for the JEPA vs MLM encoders (thesis Ch5).

Loads a frozen encoder, mean-pools last hidden states over a sample of held-out
Dolma documents into an [N, H] matrix, and reports three collapse diagnostics:
  - mean_pairwise_cosine: mean cosine similarity between document vectors
      (higher = more homogenised representations)
  - mean_per_dim_variance: average per-dimension variance (lower = more collapsed)
  - effective_rank: exp(entropy of normalised singular values) of the centered
      matrix (lower = representation lives in fewer directions)

Run for both the JEPA and MLM checkpoints; a collapsed encoder shows high cosine,
low variance, and low effective rank relative to the baseline. Reuses the same
frozen mean-pool feature extractor as the linear probes.

Usage:
  python3 jepa_health_metrics.py --model-type jepa --checkpoint <ckpt.pt>
  python3 jepa_health_metrics.py --model-type longformer --checkpoint <mlm_dir>
"""
import argparse
import glob
import json
import os

import numpy as np

from eval.config import EvalConfig
from eval.model_wrappers.jepa_wrapper import JEPAWrapper
from eval.model_wrappers.longformer_wrapper import LongformerWrapper


def read_dolma_texts(path_glob: str, n: int) -> list:
    texts = []
    for f in sorted(glob.glob(path_glob)):
        with open(f) as fh:
            for line in fh:
                if len(texts) >= n:
                    return texts
                try:
                    t = json.loads(line).get("text", "")
                except json.JSONDecodeError:
                    continue
                if t:
                    texts.append(t)
    return texts


def effective_rank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    s = s[s > 1e-12]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def mean_pairwise_cosine(X: np.ndarray) -> float:
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    G = Xn @ Xn.T
    iu = np.triu_indices(G.shape[0], k=1)
    return float(G[iu].mean())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-type", choices=["jepa", "longformer"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dolma-glob", default=os.path.expanduser("~/data/dolma_sample/json/*.json"))
    p.add_argument("--n-samples", type=int, default=2000)
    p.add_argument("--output", default=os.path.expanduser("~/eval_results/health_metrics.json"))
    args = p.parse_args()

    cfg = EvalConfig()
    wrapper = (
        JEPAWrapper(args.checkpoint, cfg.device)
        if args.model_type == "jepa"
        else LongformerWrapper(args.checkpoint, cfg.device)
    )
    wrapper.load()

    texts = read_dolma_texts(args.dolma_glob, args.n_samples)
    print(f"Loaded {len(texts)} held-out Dolma docs")
    feats = wrapper.extract_features(texts, cfg)  # [N, H]
    print(f"Features: {feats.shape}")

    metrics = {
        "model_type": args.model_type,
        "checkpoint": args.checkpoint,
        "n_samples": int(feats.shape[0]),
        "hidden_size": int(feats.shape[1]),
        "mean_pairwise_cosine": mean_pairwise_cosine(feats),
        "mean_per_dim_variance": float(feats.var(axis=0).mean()),
        "effective_rank": effective_rank(feats),
    }
    print(json.dumps(metrics, indent=2))

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    existing = {}
    if os.path.exists(args.output):
        try:
            existing = json.load(open(args.output))
        except Exception:
            existing = {}
    existing[args.model_type] = metrics
    json.dump(existing, open(args.output, "w"), indent=2)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
