#!/usr/bin/env python
"""
Adaptive local-window thresholding for novel cell-state detection.

Given Top-1 retrieval similarity scores s_(1) >= s_(2) >= ... >= s_(n), finds
the split k* maximizing the drop in mean similarity between adjacent windows of
width w:

    D(k) = mean(s[k-w:k]) - mean(s[k:k+w]),   for w <= k <= n - w

Window size w can be specified either as a fraction of the query population
(`window_fraction`, default 0.05 for reproducibility) or as an explicit integer
cell count (`window_size`, useful for ultra-rare cell populations down to ~0.1%).
"""

import argparse
import numpy as np
import pandas as pd


def resolve_window_size(
    n_cells: int,
    window_fraction: float = 0.05,
    window_size: int = None,
    min_window: int = 5,
) -> int:
    """Resolve the local window width w for a query set of size n_cells."""
    if n_cells < 2 * min_window:
        raise ValueError(
            f"Need at least {2 * min_window} query cells (got {n_cells})."
        )
    if window_size is not None:
        w = int(window_size)
    else:
        if not (0.0 < window_fraction < 0.5):
            raise ValueError(
                f"window_fraction must be in (0, 0.5), got {window_fraction}."
            )
        w = int(round(window_fraction * n_cells))
    w = max(int(min_window), w)
    max_valid = n_cells // 2
    if w > max_valid:
        w = max_valid
    return w


def adaptive_novel_threshold(
    top1_similarities: np.ndarray,
    window_fraction: float = 0.05,
    window_size: int = None,
    min_window: int = 5,
):
    """
    Compute the adaptive similarity threshold and candidate novel-cell mask.

    Parameters
    ----------
    top1_similarities : array-like of shape (n_cells,)
        Top-1 retrieval similarity score per query cell.
    window_fraction : float, default=0.05
        Fraction of query cells in each adjacent window (ignored if window_size is set).
    window_size : int or None, default=None
        Explicit number of query cells per window (overrides window_fraction).
    min_window : int, default=5
        Minimum cells per window to suppress single-cell noise.

    Returns
    -------
    dict with keys: threshold, is_novel (bool array), split_rank, max_drop, window_size.
    """
    scores = np.asarray(top1_similarities, dtype=np.float64)
    n = scores.shape[0]
    w = resolve_window_size(
        n,
        window_fraction=window_fraction,
        window_size=window_size,
        min_window=min_window,
    )

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]

    csum = np.concatenate(([0.0], np.cumsum(sorted_scores)))
    ks = np.arange(w, n - w + 1)
    upper_means = (csum[ks] - csum[ks - w]) / w
    lower_means = (csum[ks + w] - csum[ks]) / w
    drops = upper_means - lower_means

    best_idx = int(np.argmax(drops))
    k_star = int(ks[best_idx])
    max_drop = float(drops[best_idx])

    if max_drop <= 1e-12:
        max_drop = 0.0
        threshold = float(-np.inf)
        is_novel = np.zeros(n, dtype=bool)
    else:
        # Preserve ties at the boundary in the higher-similarity (known) group.
        keep = k_star
        if keep < n and sorted_scores[keep - 1] == sorted_scores[keep]:
            keep = int(np.searchsorted(-sorted_scores, -sorted_scores[k_star], side="right"))
        if keep >= n:
            max_drop = 0.0
            threshold = float(-np.inf)
            is_novel = np.zeros(n, dtype=bool)
        else:
            threshold = float(sorted_scores[keep] + (sorted_scores[keep - 1] - sorted_scores[keep]) / 2.0)
            is_novel = scores < threshold

    return {
        "threshold": threshold,
        "is_novel": is_novel,
        "split_rank": k_star,
        "max_drop": max_drop,
        "window_size": w,
        "predicted_novel_count": int(is_novel.sum()),
        "predicted_novel_fraction": float(is_novel.mean()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive local-window novel cell-state detection."
    )
    parser.add_argument(
        "--input_csv", type=str, required=True,
        help="CSV containing a column of Top-1 similarity scores per query cell.",
    )
    parser.add_argument(
        "--score_col", type=str, default="top1_similarity",
        help="Column name containing Top-1 similarity scores.",
    )
    parser.add_argument(
        "--window_fraction", type=float, default=0.05,
        help="Window width as fraction of query cells (default: 0.05 = 5%%).",
    )
    parser.add_argument(
        "--window_size", type=int, default=None,
        help="Explicit integer window width (overrides --window_fraction; e.g. for ~0.1%% rare populations).",
    )
    parser.add_argument(
        "--min_window", type=int, default=5,
        help="Minimum window width in cells (default: 5).",
    )
    parser.add_argument(
        "--output_csv", type=str, default=None,
        help="Optional output CSV path with predicted novel flags.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    res = adaptive_novel_threshold(
        df[args.score_col].to_numpy(),
        window_fraction=args.window_fraction,
        window_size=args.window_size,
        min_window=args.min_window,
    )
    print(
        f"n={len(df)} | w={res['window_size']} | k*={res['split_rank']} | "
        f"threshold={res['threshold']:.6f} | max_drop={res['max_drop']:.6f} | "
        f"novel={res['predicted_novel_count']} ({res['predicted_novel_fraction']*100:.2f}%)"
    )
    if args.output_csv:
        out = df.copy()
        out["is_novel_adaptive"] = res["is_novel"]
        out.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
