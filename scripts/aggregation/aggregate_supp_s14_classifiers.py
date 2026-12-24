#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figure S14 (Downstream Classifier Robustness).

Evaluates FAISS Top-50 Vote, Multinomial Logistic Regression, 2-layer MLP, and Cosine
Nearest-Class-Prototype on L2-normalized reference/query embeddings across 11 models on
PBMC-Ding, Arterial-Aorta, and Cerebellum-dev -> ``supp_s14_classifiers_postfix.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import reproduce_benchmark as rb  # noqa: E402
from _marker_utils import MODELS_11, find_embedding  # noqa: E402


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def eval_split(ref_emb: np.ndarray, qry_emb: np.ndarray, ref_y: np.ndarray, qry_y: np.ndarray, seeds=(0, 1, 2)) -> dict[str, float]:
    X_tr, X_te = _l2(ref_emb), _l2(qry_emb)
    classes, y_tr = np.unique(ref_y, return_inverse=True)
    c2i = {c: i for i, c in enumerate(classes)}
    valid = np.array([c in c2i for c in qry_y], dtype=bool)
    if not np.any(valid):
        return {}
    X_te_v, y_te_v = X_te[valid], np.array([c2i[c] for c in qry_y[valid]], dtype=np.int64)

    I50 = rb.search_top_k(X_tr, X_te_v, k=50, backend="faiss" if rb.HAS_FAISS else "exact")
    vote_acc = float(np.mean([np.unique(y_tr[I50[i]], return_counts=True)[0][int(np.argmax(np.unique(y_tr[I50[i]], return_counts=True)[1]))] == y_te_v[i] for i in range(len(y_te_v))]))
    centroids = _l2(np.vstack([X_tr[y_tr == cid].mean(axis=0) for cid in range(len(classes))]))
    proto_acc = float(np.mean(np.argmax(X_te_v @ centroids.T, axis=1) == y_te_v))
    lr_acc = float(np.mean([float(np.mean(LogisticRegression(max_iter=500, random_state=sd).fit(X_tr, y_tr).predict(X_te_v) == y_te_v)) for sd in seeds]))
    mlp_acc = float(np.mean([float(np.mean(MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=100, early_stopping=True, random_state=sd).fit(X_tr, y_tr).predict(X_te_v) == y_te_v)) for sd in seeds]))
    return {"FAISS Top-50 Vote": vote_acc, "Multinomial Logistic": lr_acc, "MLP": mlp_acc, "Prototype": proto_acc}


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figure S14 downstream classifiers.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    pbmc_h5 = args.data_dir / "PBMC-Ding" / "PBMC-Ding.h5ad"
    if pbmc_h5.is_file():
        adp = ad.read_h5ad(pbmc_h5)
        ct = adp.obs["CellType" if "CellType" in adp.obs.columns else "cell_type"].astype(str).to_numpy()
        splits = [np.load(args.data_dir / "PBMC-Ding" / f"split_{i}_query_index_method.npy") for i in range(1, 10)]
        for raw_m, disp_m in MODELS_11:
            acc: dict[str, list[float]] = {}
            for si, qi in enumerate(splits):
                ep = find_embedding(args.data_dir / "PBMC-Ding" / "embeddings", raw_m, si + 1)
                if ep is None:
                    continue
                emb = np.load(ep); rmask = np.ones(len(ct), dtype=bool); rmask[qi] = False
                for cname, v in eval_split(emb[rmask], emb[qi], ct[rmask], ct[qi]).items():
                    acc.setdefault(cname, []).append(v)
            for cname, vs in acc.items():
                rows.append({"dataset": "PBMC-Ding", "classifier": cname, "method": disp_m, "accuracy": round(float(np.mean(vs)), 4)})

    for ds, rh, qh, re_d, qe_d in [
        ("Arterial-Aorta", "Arterial-Aortia/aorta_sc.h5ad", "Arterial-Aortia/aorta_st.h5ad", "Arterial-Aortia/embeddings/sc", "Arterial-Aortia/embeddings/st"),
        ("Cerebellum-dev", "Cerebellum-dev/human_cerebellum.h5ad", "Cerebellum-dev/mouse_cerebellum.h5ad", "Cerebellum-dev/embeddings/human", "Cerebellum-dev/embeddings/mouse"),
    ]:
        if not ((args.data_dir / rh).is_file() and (args.data_dir / qh).is_file()):
            continue
        r_ct = ad.read_h5ad(args.data_dir / rh).obs["cell_type"].astype(str).to_numpy()
        q_ct = ad.read_h5ad(args.data_dir / qh).obs["cell_type"].astype(str).to_numpy()
        for raw_m, disp_m in MODELS_11:
            rep, qep = find_embedding(args.data_dir / re_d, raw_m, 1), find_embedding(args.data_dir / qe_d, raw_m, 1)
            if rep and qep:
                for cname, v in eval_split(np.load(rep), np.load(qep), r_ct, q_ct).items():
                    rows.append({"dataset": ds, "classifier": cname, "method": disp_m, "accuracy": round(v, 4)})

    out_csv = args.output_dir / "supp_s14_classifiers_postfix.csv"
    pd.DataFrame(rows).sort_values(["dataset", "classifier", "accuracy"], ascending=[True, True, False]).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
