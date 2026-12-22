#!/usr/bin/env python
"""Strictly zero-leakage Frozen SCimilarity (annotation_model_v1) + FAISS Top-50 across all 4 datasets with timing & VRAM."""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch, faiss
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from scimilarity import CellEmbedding, align_dataset
from scimilarity.utils import lognorm_counts

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
END2END_ROOT = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
MODEL_DIR = os.environ.get("SCIMILARITY_MODEL_DIR", os.path.join(MODELS_ROOT, "scimilarity", "annotation_model_v1"))

def get_counts(a):
    a = a.copy()
    x = a.X[:min(50, a.n_obs)]
    if sp.issparse(x): x = x.toarray()
    if not np.allclose(x, np.round(x)) and a.raw is not None and a.var_names.isin(a.raw.var_names).all():
        a.X = a.raw[:, a.var_names].X.copy()
    return a

def embed_scim(adata, ce, align_upper=False, batch_size=25000):
    n = adata.n_obs
    embs = np.empty((n, 128), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        sub = get_counts(adata[s:e])
        if "feature_name" in sub.var.columns:
            sub.var_names = sub.var["feature_name"].astype(str)
        if align_upper:
            sub.var_names = sub.var_names.str.upper()
        sub.var_names_make_unique()
        sub = align_dataset(sub, ce.gene_order)
        sub.layers["counts"] = sub.X
        sub = lognorm_counts(sub)
        embs[s:e] = ce.get_embeddings(sub.X)
    return embs

def run_pair(ds_name, ref, qry, ref_ct, qry_ct, out_dir, ce, align_upper=False):
    os.makedirs(out_dir, exist_ok=True)
    y_ref = ref.obs[ref_ct].astype(str).to_numpy()
    y_qry = qry.obs[qry_ct].astype(str).to_numpy()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    Er = embed_scim(ref, ce, align_upper=align_upper)
    faiss.normalize_L2(Er)
    idx = faiss.IndexFlatIP(Er.shape[1]); idx.add(Er)
    t_off = time.perf_counter() - t0

    t1 = time.perf_counter()
    Eq = embed_scim(qry, ce, align_upper=align_upper)
    faiss.normalize_L2(Eq)
    _, I = idx.search(Eq, 50)
    preds = []
    for row in I:
        v, c = np.unique(y_ref[row], return_counts=True)
        preds.append(v[np.argmax(c)])
    yp = np.array(preds)
    t_inf = time.perf_counter() - t1
    pk = torch.cuda.max_memory_allocated() / 1e6

    rec = {
        "dataset": ds_name, "method": "SCimilarity (frozen retrieval)",
        "accuracy": float(accuracy_score(y_qry, yp)),
        "macro_f1": float(f1_score(y_qry, yp, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry, yp, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry, yp)),
        "train_sec": round(t_off, 2), "infer_sec": round(t_inf, 2), "peak_gpu_mb": round(pk, 1),
    }
    print(" ", rec, flush=True)
    np.save(os.path.join(out_dir, "pred_scimilarity_frozen.npy"), yp)
    return rec

def main():
    ce = CellEmbedding(MODEL_DIR, use_gpu=True)
    rows = []
    # 1. Arterial-Aorta
    rows.append(run_pair("Arterial-Aorta",
                         sc.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia", "aorta_sc.h5ad")),
                         sc.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia", "aorta_st.h5ad")),
                         "cell_type", "cell_type", os.path.join(END2END_ROOT, "aorta"), ce))
    # 2. Pancreas 4 splits
    pan = sc.read_h5ad(os.path.join(DATA_ROOT, "Pancreas", "pancreas.h5ad"))
    for tech in sorted(pan.obs["tech"].astype(str).unique()):
        rows.append(run_pair(f"Pancreas ({tech})",
                             pan[pan.obs["tech"].astype(str) != tech].copy(),
                             pan[pan.obs["tech"].astype(str) == tech].copy(),
                             "celltype", "celltype", os.path.join(END2END_ROOT, "pancreas", tech), ce))
    # 3. PBMC-2026 (Zero-Leakage)
    rows.append(run_pair("PBMC-2026 (Zero-Leakage)",
                         sc.read_h5ad(os.path.join(END2END_ROOT, "pbmc2026", "ref_pbmc_ding.h5ad")),
                         sc.read_h5ad(os.path.join(END2END_ROOT, "pbmc2026", "qry_pbmc_2026_v1.h5ad")),
                         "cell_type", "cell_type", os.path.join(END2END_ROOT, "pbmc2026"), ce))
    # 4. Cerebellum-dev (h->m)
    rows.append(run_pair("Cerebellum-dev (h->m)",
                         sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev", "human.h5ad")),
                         sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev", "mouse.h5ad")),
                         "cell_type", "cell_type", os.path.join(END2END_ROOT, "cerebellum"), ce, align_upper=True))
    os.makedirs(END2END_ROOT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(END2END_ROOT, "scimilarity_all4_summary.csv"), index=False)
    print("ALL_SCIMILARITY_4DS_DONE", flush=True)

if __name__ == "__main__":
    main()
