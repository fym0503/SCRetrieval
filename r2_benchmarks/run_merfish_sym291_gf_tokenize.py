import time, json, pickle
import numpy as np, anndata as ad, scipy.sparse as sp

import os, sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
OUT = os.environ.get("SCRET_MERFISH_DIR", os.path.join(DATA_ROOT, "merfish_control"))
MER_H5 = os.environ.get("SCRET_MERFISH_H5AD", os.path.join(OUT, "X5704ADHC.h5ad"))
if not os.path.exists(MER_H5) and os.path.exists(os.path.join(OUT, "ADHC1_MERFISH.h5ad")):
    MER_H5 = os.path.join(OUT, "ADHC1_MERFISH.h5ad")
SCIM_DIR = os.environ.get("SCIMILARITY_MODEL_DIR", os.path.join(MODELS_ROOT, "scimilarity", "annotation_model_v1"))
SCGPT_REPO_DIR = os.environ.get("SCGPT_REPO_DIR", os.path.join(MODELS_ROOT, "scGPT"))
SCGPT_CKPT_DIR = os.environ.get("SCGPT_CKPT_DIR", os.path.join(MODELS_ROOT, "scGPT-human"))
GF_V1_DIR = os.environ.get("GENEFORMER_V1_DIR", os.path.join(MODELS_ROOT, "gf_v1_12L_30M"))
if not os.path.exists(os.path.join(GF_V1_DIR, "gene_median_dictionary_gc30M.pkl")):
    for _sub in ("gf-12L-30M-i2048", "Geneformer-V1-10M"):
        if os.path.exists(os.path.join(GF_V1_DIR, _sub, "gene_median_dictionary_gc30M.pkl")):
            GF_V1_DIR = os.path.join(GF_V1_DIR, _sub)
            break
sys.path.insert(0, os.path.join(REPO_ROOT, "quantitative_metrics"))

t0 = time.time()
D = GF_V1_DIR

with open(f"{D}/gene_median_dictionary_gc30M.pkl", "rb") as f: med_dict = pickle.load(f)
with open(f"{D}/token_dictionary_gc30M.pkl", "rb") as f: tok_dict = pickle.load(f)
pad_id = tok_dict["<pad>"]
allowed = set(med_dict.keys()) & set(tok_dict.keys())

ref_100k = ad.read_h5ad(f"{OUT}/ref_100k_stratified.h5ad")
inh_25k = ad.read_h5ad(f"{OUT}/sc_inhouse_25k.h5ad")
mer = ad.read_h5ad(MER_H5)
shared_291 = set(json.load(open(f"{OUT}/meta_100k.json"))["shared_291"])

def mask_to_291(a):
    seen = set()
    m = []
    for fn in a.var["feature_name"].astype(str):
        if fn in shared_291 and fn not in seen:
            seen.add(fn); m.append(True)
        else:
            m.append(False)
    return a[:, m].copy()

ref_291 = mask_to_291(ref_100k)
inh_291 = mask_to_291(inh_25k)
mer_291 = mask_to_291(mer)

def tokenize_anndata(a, tag):
    ts = time.time()
    X_raw = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
    tot = np.asarray(X_raw.sum(axis=1)).ravel().astype(np.float32)
    ensg_all = a.var["ensembl_id"].astype(str).tolist()
    keep_cols, kept_ensg = [], []
    seen = set()
    for i, eid in enumerate(ensg_all):
        if eid in allowed and eid not in seen:
            seen.add(eid); keep_cols.append(i); kept_ensg.append(eid)
    X = X_raw[:, keep_cols].tocsr()
    g_med = np.array([med_dict[g] for g in kept_ensg], dtype=np.float32)
    g_tok = np.array([tok_dict[g] for g in kept_ensg], dtype=np.int64)
    n = X.shape[0]
    indptr, indices, data = X.indptr, X.indices, X.data
    flat_toks = []
    lens = np.empty(n, dtype=np.int32)
    for i in range(n):
        s, e = indptr[i], indptr[i+1]
        cols = indices[s:e]; vals = data[s:e].astype(np.float32)
        pos = vals > 0
        cols, vals = cols[pos], vals[pos]
        if len(vals) == 0:
            seq = np.array([pad_id], dtype=np.int32)
        else:
            norm = (vals / max(tot[i], 1.0) * 10000.0) / g_med[cols]
            order = np.argsort(-norm, kind="mergesort")
            seq = g_tok[cols[order]].astype(np.int32)
        flat_toks.append(seq)
        lens[i] = len(seq)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    np.savez(f"{OUT}/gf_tok_{tag}.npz", toks=np.concatenate(flat_toks), offsets=offsets, lens=lens, pad_id=np.int32(pad_id))
    print(f"  [GF tok {tag:12s}] n={n:6d}, matched_ensg={len(kept_ensg):3d}, med_len={int(np.median(lens)):3d}, max={int(lens.max()):3d} ({time.time()-ts:.1f}s)", flush=True)

tokenize_anndata(ref_291, "ref100k_291g")
tokenize_anndata(inh_291, "inh_291g")
tokenize_anndata(mer_291, "merfish_291g")
tokenize_anndata(mer, "merfish")
np.savez(
    f"{OUT}/gf_labels.npz",
    ref100k_ct=ref_100k.obs["celltype"].astype(str).to_numpy(),
    ref100k_st=ref_100k.obs["Study"].astype(str).to_numpy(),
    q_inh_ct=inh_25k.obs["celltype"].astype(str).to_numpy(),
    q_mer_ct=mer.obs["celltype"].astype(str).to_numpy(),
)
print(f"[SYM291 GF TOK DONE] {time.time()-t0:.1f}s", flush=True)
