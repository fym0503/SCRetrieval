#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figures S11-S13 (Retrieval Depth K Sensitivity).

Invokes ``scripts/reproduce_benchmark.py`` across K in {10, 20, 30, 50, 100} on PBMC-Ding,
Arterial-Aorta, and Cerebellum-dev for all 12 methods and writes
``supp_s11_s13_k_sensitivity_postfix.csv``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
K_VALUES = [10, 20, 30, 50, 100]
TARGET_DATASETS = ["PBMC-Ding", "Arterial-Aorta", "Cerebellum-dev"]


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figures S11-S13 K-sensitivity.")
    p.add_argument("--data-dir", type=Path, required=True, help="Root benchmark data directory")
    p.add_argument("--backend", choices=["faiss", "exact"], default="faiss")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    bench = REPO_ROOT / "scripts" / "reproduce_benchmark.py"
    with tempfile.TemporaryDirectory() as tmpd:
        for k in K_VALUES:
            tmp_csv = Path(tmpd) / f"bench_k{k}.csv"
            subprocess.run(
                [sys.executable, str(bench), "--data_dir", str(args.data_dir), "--datasets", *TARGET_DATASETS,
                 "--backend", args.backend, "--k", str(k), "--output_csv", str(tmp_csv)],
                check=True,
            )
            for _, r in pd.read_csv(tmp_csv).iterrows():
                rows.append({
                    "dataset": r["dataset"], "method": r["method"], "k": int(k),
                    "accuracy": float(r["accuracy_composite"]),
                    "diversity": float(r["diversity_composite"]),
                    "fairness": float(r["fairness_composite"]),
                })

    out_csv = args.output_dir / "supp_s11_s13_k_sensitivity_postfix.csv"
    pd.DataFrame(rows).sort_values(["dataset", "method", "k"]).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
