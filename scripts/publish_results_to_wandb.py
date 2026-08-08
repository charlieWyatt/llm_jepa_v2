#!/usr/bin/env python3
"""Publish JEPA/MLM eval results to a single W&B run (repro/jepa-mlm-probe).

The probe/health scripts only write JSON. This scans ~/eval_results and logs
every numeric metric to a dedicated W&B run so the probe accuracies and collapse
metrics appear on the dashboard. Idempotent: it resumes a fixed run id, so the
pipeline can call it after each stage and the same dashboard entry fills in
progressively (JEPA probes, then MLM probes, then health).

Usage: python3 scripts/publish_results_to_wandb.py
"""
import glob
import json
import os

import wandb

RESULTS_DIR = os.path.expanduser(os.environ.get("EVAL_RESULTS_DIR", "~/eval_results"))


def load(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def flatten(obj, prefix=""):
    """Flatten nested dicts into dotted keys, keeping only numeric leaves."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}/"))
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out[prefix.rstrip("/")] = obj
    return out


def model_prefix(fname: str) -> str:
    base = os.path.basename(fname).lower()
    if "jepa" in base:
        return "jepa"
    if "longformer" in base or "mlm" in base:
        return "mlm"
    return "misc"


def main():
    metrics = {}

    # IMDB probe files: <model>_..._imdb_results.json  -> {accuracy, f1}
    for f in glob.glob(os.path.join(RESULTS_DIR, "*imdb_results.json")):
        d = load(f)
        if d:
            for k, v in flatten(d, f"{model_prefix(f)}/imdb/").items():
                metrics[k] = v

    # Suite files: <name>_eval_results.json -> {glue:{task:{...}}, longbench:{overall:{...}}}
    for f in glob.glob(os.path.join(RESULTS_DIR, "*_eval_results.json")):
        if "imdb" in os.path.basename(f):
            continue
        d = load(f)
        if d:
            for k, v in flatten(d, f"{model_prefix(f)}/").items():
                metrics[k] = v

    # Health metrics: {jepa:{...}, longformer:{...}}
    h = load(os.path.join(RESULTS_DIR, "health_metrics.json"))
    if h:
        for model, m in h.items():
            for k, v in flatten(m, f"{'jepa' if 'jepa' in model else 'mlm'}/health/").items():
                metrics[k] = v

    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT", "llm_jepa_training"),
        id="ch5-eval-results",
        resume="allow",
        name="ch5-eval-results",
        job_type="eval",
    )
    for k, v in metrics.items():
        run.summary[k] = v
    print(f"Published {len(metrics)} metrics to W&B: {run.url}")
    for k in sorted(metrics):
        print(f"  {k} = {metrics[k]}")
    wandb.finish()


if __name__ == "__main__":
    main()
