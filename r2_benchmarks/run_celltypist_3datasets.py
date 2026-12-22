import os, time
import numpy as np
import pandas as pd
import scanpy as sc
import celltypist
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

def prep_log1p(a):
    a = a.copy()
    x = a.X[:min(50, a.n_obs)]
    if hasattr(x, "toarray"): x = x.toarray()
    if np.allclose(x, np.round(x)) or float(np.nanmax(x)) > 50.0:
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    return a

def eval_ct_pair(ds_name, ref, qry, ref_ct, qry_ct, out_dir, align_upper=False):
    os.makedirs(out_dir, exist_ok=True)
    ref = ref.copy(); qry = qry.copy()
    if "feature_name" in ref.var.columns:
        ref.var_names = ref.var["feature_name"].astype(str)
    if "feature_name" in qry.var.columns:
        qry.var_names = qry.var["feature_name"].astype(str)
    if align_upper:
        ref.var_names = ref.var_names.str.upper()
        qry.var_names = qry.var_names.str.upper()
    ref.var_names_make_unique(); qry.var_names_make_unique()
    common = ref.var_names.intersection(qry.var_names)
    print(f"[{ds_name}] ref={ref.n_obs}, qry={qry.n_obs}, common_genes={len(common)}", flush=True)
    ref = prep_log1p(ref[:, common])
    qry = prep_log1p(qry[:, common])
    y_true = qry.obs[qry_ct].astype(str).to_numpy()
    t0 = time.perf_counter()
    model = celltypist.train(ref, labels=ref_ct, n_jobs=16, use_SGD=False, feature_selection=True)
    t_train = time.perf_counter() - t0
    rows = []
    for mv in [False, True]:
        t1 = time.perf_counter()
        pred = celltypist.annotate(qry, model=model, majority_voting=mv)
        t_inf = time.perf_counter() - t1
        col = "majority_voting" if mv else "predicted_labels"
        y_pred = pred.predicted_labels[col].astype(str).to_numpy()
        rec = {
            "dataset": ds_name,
            "method": f"CellTypist (mv={mv})",
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
            "train_sec": round(t_train, 2),
            "infer_sec": round(t_inf, 2),
            "peak_gpu_mb": 0.0,
        }
        print(" ", rec, flush=True)
        rows.append(rec)
        np.save(os.path.join(out_dir, f"pred_celltypist_mv{mv}.npy"), y_pred)
    return rows

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
END2END_ROOT = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))

all_rows = []

# 1. Pancreas: all 4 leave-one-platform-out splits
pan = sc.read_h5ad(os.path.join(DATA_ROOT, "Pancreas", "pancreas.h5ad"))
pan_rows = []
for tech in sorted(pan.obs["tech"].astype(str).unique()):
    ref_p = pan[pan.obs["tech"].astype(str) != tech].copy()
    qry_p = pan[pan.obs["tech"].astype(str) == tech].copy()
    pan_rows.extend(eval_ct_pair(f"Pancreas ({tech})", ref_p, qry_p, "celltype", "celltype",
                                 os.path.join(END2END_ROOT, "pancreas", tech)))
pd.DataFrame(pan_rows).to_csv(os.path.join(END2END_ROOT, "pancreas", "celltypist_results.csv"), index=False)
all_rows.extend(pan_rows)

# 2. PBMC-Ding -> PBMC-2026 V1 (Zero-leakage Nov 2026 JCI Insight)
ref_pb = sc.read_h5ad(os.path.join(END2END_ROOT, "pbmc2026", "ref_pbmc_ding.h5ad"))
qry_pb = sc.read_h5ad(os.path.join(END2END_ROOT, "pbmc2026", "qry_pbmc_2026_v1.h5ad"))
pb_rows = eval_ct_pair("PBMC-2026 (Zero-Leakage)", ref_pb, qry_pb, "cell_type", "cell_type",
                       os.path.join(END2END_ROOT, "pbmc2026"))
pd.DataFrame(pb_rows).to_csv(os.path.join(END2END_ROOT, "pbmc2026", "celltypist_results.csv"), index=False)
all_rows.extend(pb_rows)

# 3. Cerebellum-dev (Cross-species human -> mouse, zero-leakage)
ref_cb = sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev", "human.h5ad"))
qry_cb = sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev", "mouse.h5ad"))
cb_rows = eval_ct_pair("Cerebellum-dev (h->m)", ref_cb, qry_cb, "cell_type", "cell_type",
                       os.path.join(END2END_ROOT, "cerebellum"), align_upper=True)
pd.DataFrame(cb_rows).to_csv(os.path.join(END2END_ROOT, "cerebellum", "celltypist_results.csv"), index=False)
all_rows.extend(cb_rows)

os.makedirs(END2END_ROOT, exist_ok=True)
pd.DataFrame(all_rows).to_csv(os.path.join(END2END_ROOT, "celltypist_all3_summary.csv"), index=False)
print("ALL_CELLTYPIST_3DS_DONE", flush=True)
