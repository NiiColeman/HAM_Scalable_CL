"""Accuracy matrix and summary metrics from TreeLoRA prediction files (results-<round>-<task>-<name>.json).

    python scripts/collect_treelora.py <predictions dir> <comma-separated task order> [--json out.json]

Works for full runs (every round) and for HAM's final merges (only the last round). Reports the
final average accuracy (mean of the last round, "Last Average" in TreeLoRA's collector, AA in
O-LoRA's papers) and, when every round exists, the mean over all entries and backward transfer.
"""
import argparse
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("pred_dir")
p.add_argument("tasks")
p.add_argument("--json")
a = p.parse_args()
tasks = a.tasks.split(",")
T = len(tasks)
M = np.full((T, T), np.nan)          # M[round, task]
for r in range(T):
    for t in range(r + 1):
        f = os.path.join(a.pred_dir, f"results-{r}-{t}-{tasks[t]}.json")
        if os.path.exists(f):
            M[r, t] = 100.0 * json.load(open(f))["eval"]["accuracy"]
last = M[T - 1]
out = {"tasks": tasks, "final_average_accuracy": float(np.nanmean(last)), "final_per_task": last.tolist()}
if not np.isnan(M[np.tril_indices(T)]).any():
    out["all_average"] = float(np.mean(M[np.tril_indices(T)]))
    out["bwt"] = float(np.mean([M[T - 1, t] - M[t, t] for t in range(T - 1)])) if T > 1 else 0.0
    out["matrix"] = M.tolist()
print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k != "matrix"}))
if a.json:   # missing entries are written as null
    clean = lambda v: [clean(x) for x in v] if isinstance(v, list) else (None if isinstance(v, float) and np.isnan(v) else v)  # noqa: E731
    json.dump({k: clean(v) for k, v in out.items()}, open(a.json, "w"), indent=2)
