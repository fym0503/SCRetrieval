#!/usr/bin/env python3
"""Upstream aggregation CLI for Supplementary Figures S11-S13 (K-Sensitivity) and S14 (Classifiers).

Regenerates from raw benchmark ``.h5ad`` files and precomputed model embeddings:
  - ``--tasks s11_s13`` -> ``supp_s11_s13_k_sensitivity_postfix.csv``
      Invokes ``scripts/reproduce_benchmark.py`` across retrieval depths K in
      {10, 20, 30, 50, 100} on PBMC-Ding (9 splits), Arterial-Aorta, and Cerebellum-dev
      for all 12 methods (including CellFishing.jl) using the official 21-metric suite.
  - ``--tasks s14`` -> ``supp_s14_classifiers_postfix.csv``
      Compares four downstream label-transfer heads on L2-normalized reference/query
      embeddings across 11 embedding models on PBMC-Ding, Arterial-Aorta, and Cerebellum-dev:
      ``FAISS Top-50 Vote``, ``Multinomial Logistic``, ``MLP`` (2-layer), and ``Prototype``
      (cosine nearest-class centroid), averaged over multiple random seeds.

Usage:
    python scripts/aggregation/aggregate_supp_s11_s14_sensitivity.py \
        --tasks all \
        --data-dir ./data \
        --output-dir results/source_data/supp
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import reproduce_benchmark as rb  # noqa: E402

K_VALUES = [10, 20, 30, 50, 100]
TARGET_DATASETS = ["PBMC-Ding", "Arterial-Aorta", "Cerebellum-dev"]
MODELS_11 = [
    ("uce", "UCE"),
    ("scfoundation", "scFoundation"),
    ("scimilarity", "SCimilarity"),
    ("cellplm", "CellPLM"),
    ("scmulan", "scMuLan"),
    ("scgpt", "scGPT"),
    ("geneformer", "Geneformer"),
    ("scvi", "scVI"),
    ("linearscvi", "LDVAE"),
    ("pca", "PCA"),
    ("cellblast", "CellBlast"),
]


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _find_embedding(emb_dir: Path, raw_m: str, split_i: int = 1) -> Path | None:
    if not emb_dir.is_dir():
        return None
    t1 = f"embeds_{raw_m.lower()}.npy"
    t2 = f"/{raw_m.lower()}/method_{split_i}.npy"
    for p in emb_dir.rglob("*.npy"):
        if p.name.lower() == t1 or t2 in p.as_posix().lower():
            return p
    return None


def _eval_split_classifiers(
    ref_emb: np.ndarray,
    qry_emb: np.ndarray,
    ref_y: np.ndarray,
    qry_y: np.ndarray,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, float]:
    X_tr = _l2_normalize(ref_emb)
    X_te = _l2_normalize(qry_emb)
    classes, y_tr = np.unique(ref_y, return_inverse=True)
    cls_to_id = {c: i for i, c in enumerate(classes)}
    valid = np.array([c in cls_to_id for c in qry_y], dtype=bool)
    if not np.any(valid):
        return {}
    X_te_v = X_te[valid]
    y_te_v = np.array([cls_to_id[c] for c in qry_y[valid]], dtype=np.int64)

    # 1. FAISS Top-50 Majority Vote
    I50 = rb.search_top_k(X_tr, X_te_v, k=50, backend="faiss" if rb.HAS_FAISS else "exact")
    vote_correct = []
    for i in range(len(y_te_v)):
        vals, cnts = np.unique(y_tr[I50[i]], return_counts=True)
        vote_correct.append(vals[int(np.argmax(cnts))] == y_te_v[i])
    acc_vote = float(np.mean(vote_correct))

    # 2. Nearest-Class-Prototype (cosine centroid)
    centroids = _l2_normalize(np.vstack([X_tr[y_tr == cid].mean(axis=0) for cid in range(len(classes))]))
    acc_proto = float(np.mean(np.argmax(X_te_v @ centroids.T, axis=1) == y_te_v))

    # 3. Multinomial Logistic Regression (seed-averaged)
    lr_accs = []
    for sd in seeds:
        clf = LogisticRegression(max_iter=500, C=1.0, random_state=sd)
        clf.fit(X_tr, y_tr)
        lr_accs.append(float(np.mean(clf.predict(X_te_v) == y_te_v)))

    # 4. 2-layer MLP (seed-averaged)
    mlp_accs = []
    for sd in seeds:
        mlp = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=100, early_stopping=True, random_state=sd)
        mlp.fit(X_tr, y_tr)
        mlp_accs.append(float(np.mean(mlp.predict(X_te_v) == y_te_v)))

    return {
        "FAISS Top-50 Vote": acc_vote,
        "Multinomial Logistic": float(np.mean(lr_accs)),
        "MLP": float(np.mean(mlp_accs)),
        "Prototype": acc_proto,
    }


def aggregate_s11_s13(data_dir: Path, output_dir: Path, backend: str = "faiss") -> None:
    """Evaluate official Accuracy / Diversity / Fairness across K in {10, 20, 30, 50, 100}."""
    rows: list[dict[str, object]] = []
    bench_script = REPO_ROOT / "scripts" / "reproduce_benchmark.py"
    with tempfile.TemporaryDirectory() as tmpd:
        for k in K_VALUES:
            tmp_csv = Path(tmpd) / f"bench_k{k}.csv"
            cmd = [
                sys.executable, str(bench_script),
                "--data_dir", str(data_dir),
                "--datasets", *TARGET_DATASETS,
                "--backend", backend,
                "--k", str(k),
                "--output_csv", str(tmp_csv),
            ]
            subprocess.run(cmd, check=True)
            df_k = pd.read_csv(tmp_csv)
            for _, r in df_k.iterrows():
                rows.append({
                    "dataset": r["dataset"],
                    "method": r["method"],
                    "k": int(k),
                    "accuracy": float(r["accuracy_composite"]),
                    "diversity": float(r["diversity_composite"]),
                    "fairness": float(r["fairness_composite"]),
                })

    out_csv = output_dir / "supp_s11_s13_k_sensitivity_postfix.csv"
    pd.DataFrame(rows).sort_values(["dataset", "method", "k"]).to_csv(out_csv, index=False)
    print(f"Wrote S11-S13 K-sensitivity table ({len(rows)} rows) -> {out_csv}")


def aggregate_s14(data_dir: Path, output_dir: Path) -> None:
    """Evaluate 4 downstream classifiers across 11 embedding models on PBMC, Aorta, and Cerebellum."""
    rows: list[dict[str, object]] = []

    # 1. PBMC-Ding (9 cross-platform splits)
    pbmc_h5 = data_dir / "PBMC-Ding" / "PBMC-Ding.h5ad"
    if pbmc_h5.is_file():
        adata = ad.read_h5ad(pbmc_h5)
        ct_col = "CellType" if "CellType" in adata.obs.columns else "cell_type"
        ct = adata.obs[ct_col].astype(str).to_numpy()
        splits = [np.load(data_dir / "PBMC-Ding" / f"split_{i}_query_index_method.npy") for i in range(1, 10)]
        for raw_m, disp_m in MODELS_11:
            acc_by_clf: dict[str, list[float]] = {}
            for si, qi in enumerate(splits):
                ep = _find_embedding(data_dir / "PBMC-Ding" / "embeddings", raw_m, si + 1)
                if ep is None:
                    continue
                emb = np.load(ep)
                rmask = np.ones(len(ct), dtype=bool)
                rmask[qi] = False
                for cname, val in _eval_split_classifiers(emb[rmask], emb[qi], ct[rmask], ct[qi]).items():
                    acc_by_clf.setdefault(cname, []).append(val)
            for cname, vals in acc_by_clf.items():
                rows.append({"dataset": "PBMC-Ding", "classifier": cname, "method": disp_m, "accuracy": round(float(np.mean(vals)), 4)})

    # 2. Paired benchmarks: Arterial-Aorta & Cerebellum-dev
    paired_specs = [
        ("Arterial-Aorta", "Arterial-Aortia/aorta_sc.h5ad", "Arterial-Aortia/aorta_st.h5ad", "cell_type", "Arterial-Aortia/embeddings/sc", "Arterial-Aortia/embeddings/st"),
        ("Cerebellum-dev", "Cerebellum-dev/human_cerebellum.h5ad", "Cerebellum-dev/mouse_cerebellum.h5ad", "cell_type", "Cerebellum-dev/embeddings/human", "Cerebellum-dev/embeddings/mouse"),
    ]
    for ds_name, rh, qh, ct_col, re_d, qe_d in paired_specs:
        if not ((data_dir / rh).is_file() and (data_dir / qh).is_file()):
            continue
        ref_ad = ad.read_h5ad(data_dir / rh)
        qry_ad = ad.read_h5ad(data_dir / qh)
        ref_ct = ref_ad.obs[ct_col].astype(str).to_numpy()
        qry_ct = qry_ad.obs[ct_col].astype(str).to_numpy()
        for raw_m, disp_m in MODELS_11:
            ref_ep = _find_embedding(data_dir / re_d, raw_m, 1)
            qry_ep = _find_embedding(data_dir / qe_d, raw_m, 1)
            if ref_ep is None or qry_ep is None:
                continue
            for cname, val in _eval_split_classifiers(np.load(ref_ep), np.load(qry_ep), ref_ct, qry_ct).items():
                rows.append({"dataset": ds_name, "classifier": cname, "method": disp_m, "accuracy": round(val, 4)})

    out_csv = output_dir / "supp_s14_classifiers_postfix.csv"
    pd.DataFrame(rows).sort_values(["dataset", "classifier", "accuracy"], ascending=[True, True, False]).to_csv(out_csv, index=False)
    print(f"Wrote S14 downstream classifier table ({len(rows)} rows) -> {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate S11-S13 K-sensitivity and S14 downstream classifiers.")
    parser.add_argument("--tasks", choices=["all", "s11_s13", "s14"], default="all")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root benchmark data directory (same layout as reproduce_benchmark.py)")
    parser.add_argument("--backend", choices=["faiss", "exact"], default="faiss" if rb.HAS_FAISS else "exact")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Supp CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.tasks in ("all", "s11_s13"):
        aggregate_s11_s13(args.data_dir, args.output_dir, backend=args.backend)
    if args.tasks in ("all", "s14"):
        aggregate_s14(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
