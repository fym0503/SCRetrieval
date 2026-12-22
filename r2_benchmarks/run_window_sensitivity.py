#!/usr/bin/env python3
"""
Controlled simulation demonstrating adaptive novel-cell detection window sizing
(--window_fraction / --window_size) for rare populations down to 0.1% prevalence
(Reviewer #4 Optional Suggestion).
"""
import os
import sys
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "downstream_analysis", "novel_celltype_detection"))
from adaptive_threshold import adaptive_novel_threshold


def run_simulation(n_cells: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for prev in [0.001, 0.005, 0.01, 0.05]:
        n_novel = int(round(n_cells * prev))
        n_known = n_cells - n_novel
        scores = np.concatenate([
            rng.normal(loc=0.58, scale=0.05, size=n_novel),
            rng.normal(loc=0.84, scale=0.05, size=n_known),
        ])
        y_true = np.array([1] * n_novel + [0] * n_known, dtype=int)
        for wf in [0.001, 0.005, 0.01, 0.05]:
            res = adaptive_novel_threshold(scores, window_fraction=wf)
            y_pred = res["is_novel"].astype(int)
            tp = int(((y_pred == 1) & (y_true == 1)).sum())
            fp = int(((y_pred == 1) & (y_true == 0)).sum())
            fn = int(((y_pred == 0) & (y_true == 1)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            rows.append({
                "true_prevalence": prev,
                "n_novel_true": n_novel,
                "window_fraction": wf,
                "window_size": res["window_size"],
                "pred_novel_n": int(y_pred.sum()),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run_simulation()
    print(df.to_string(index=False))
