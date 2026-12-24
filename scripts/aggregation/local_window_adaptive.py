"""Simple label-free adaptive similarity boundary.

The same local-window maximum-drop rule is used for marker neighborhoods and
novel-cell thresholds. Scores must be oriented so larger means more similar.
"""

from __future__ import annotations

import numpy as np


def local_window_boundary(scores, width=None, width_fraction=0.01, min_width=5):
    """Find the largest two-sided local mean drop in a ranked score curve.

    Parameters
    ----------
    scores : array-like
        Similarity scores. They are sorted from high to low internally.
    width : int or None
        Number of scores in each local window. If None, use
        ``max(min_width, round(width_fraction * n))``.
    width_fraction : float
        Fraction used when ``width`` is None.
    min_width : int
        Minimum automatic window size.

    Returns
    -------
    dict
        ``knee_rank`` is the number of high-scoring cells before the boundary,
        ``threshold`` is the score cutoff between the two sides, and ``drop``
        is the largest difference between the two local means.
    """
    ranked = np.sort(np.asarray(scores, dtype=float))[::-1]
    n = len(ranked)
    if width is None:
        width = max(min_width, int(round(width_fraction * n)))
    width = min(max(1, int(width)), n)
    result = {
        "threshold": np.nan,
        "knee_rank": np.nan,
        "knee_score": np.nan,
        "drop": np.nan,
        "window": width,
        "n_below_threshold": np.nan,
        "fraction_below_threshold": np.nan,
        "status": "not_applicable",
    }
    if n < 2 * width + 1 or not np.isfinite(ranked).all():
        return result

    candidates = np.arange(width, n - width + 1)
    cs = np.concatenate([[0.0], np.cumsum(ranked)])
    left_means = (cs[candidates] - cs[candidates - width]) / float(width)
    right_means = (cs[candidates + width] - cs[candidates]) / float(width)
    drops = left_means - right_means
    best_index = int(np.argmax(drops))
    boundary = int(candidates[best_index])
    result.update(
        knee_rank=boundary,
        knee_score=float(ranked[boundary - 1]),
        drop=float(drops[best_index]),
        left_mean=float(left_means[best_index]),
        right_mean=float(right_means[best_index]),
    )
    if drops[best_index] <= 0:
        result["status"] = "no_positive_drop"
        return result

    # Do not split a tie at the boundary. Expand only when the two sides have
    # exactly the same score.
    keep = boundary
    if keep < n and ranked[keep - 1] == ranked[keep]:
        keep = int(np.searchsorted(-ranked, -ranked[boundary], side="right"))
    if keep == n:
        result["status"] = "no_separating_score"
        return result

    threshold = ranked[keep] + (ranked[keep - 1] - ranked[keep]) / 2.0
    result.update(
        threshold=float(threshold),
        n_below_threshold=n - keep,
        fraction_below_threshold=(n - keep) / n,
        status="found",
    )
    return result


def marker_neighborhood(scores, width=10):
    """Return the number of marker-recovery neighbors to retain."""
    result = local_window_boundary(scores, width=width)
    result["keep"] = (
        int(len(scores) - result["n_below_threshold"])
        if result["status"] == "found"
        else len(scores)
    )
    return result


def novel_threshold(scores, width=None, width_fraction=0.01, min_width=5):
    """Return a novel-cell threshold from the same local boundary rule."""
    return local_window_boundary(
        scores,
        width=width,
        width_fraction=width_fraction,
        min_width=min_width,
    )
