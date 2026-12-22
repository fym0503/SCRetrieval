#!/usr/bin/env python
"""
Update Major 3 MERFISH 295-gene decomposition to exact Manuscript Geneformer-12L-30M (V1)
using the IDENTICAL Yang 40k reference split, 291-gene shared panel, and exact MAP@50 evaluation
from run_gpu0_merfish_and_scanvi.py.
"""
import os, sys, json, time, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import faiss, torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel
from sklearn.metrics import f1_score, balanced_accuracy_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
sys.path.insert(0, os.path.join(REPO_ROOT, "quantitative_metrics"))
from metrics import evaluate_ranked_results

BASE_M = os.environ.get("SCRET_MERFISH_DIR", os.path.join(DATA_ROOT, "merfish_control"))
OUT_M = os.path.join(BASE_M, "results_v2")
os.makedirs(OUT_M, exist_ok=True)
V1_ROOT = os.environ.get("GENEFORMER_V1_DIR", os.path.join(MODELS_ROOT, "gf_v1_12L_30M"))
PRETRAINED_DIR = os.path.join(V1_ROOT, "gf-12L-30M-i2048")
DICT_DIR = os.path.join(V1_ROOT, "geneformer", "gene_dictionaries_30m")
TOKEN_DICT_PATH = os.path.join(DICT_DIR, "token_dictionary_gc30M.pkl")
GENE_NAME_ID_PATH = os.path.join(DICT_DIR, "gene_name_id_dict_gc30M.pkl")
MEDIAN_DICT_PATH = os.path.join(DICT_DIR, "gene_median_dictionary_gc30M.pkl")
GF104_GENE_DICT_PATH = os.environ.get("GENEFORMER_V2_GENE_DICT", GENE_NAME_ID_PATH)
SHARED_7 = {"Neuron", "Oligodendrocyte", "Astrocyte", "Microglia", "Endothelial", "OPC", "Pericyte"}
DEVICE = torch.device("cuda")


def map_and_tokenize_v1(adata, token_dict, gene_name_id, median_dict, max_len=2048):
    var_names = adata.var_names.astype(str).tolist()
    ens_col = adata.var["ensembl_id"].astype(str).tolist() if "ensembl_id" in adata.var.columns else [None] * adata.n_vars
    feat_names = adata.var["feature_name"].astype(str).tolist() if "feature_name" in adata.var.columns else var_names
    ens_ids = []
    for vn, ec, fn in zip(var_names, ens_col, feat_names):
        e = None
        if ec is not None and ec.split(".")[0] in token_dict:
            e = ec.split(".")[0]
        elif vn.split(".")[0] in token_dict:
            e = vn.split(".")[0]
        elif fn in gene_name_id and gene_name_id[fn] in token_dict:
            e = gene_name_id[fn]
        elif fn.upper() in gene_name_id and gene_name_id[fn.upper()] in token_dict:
            e = gene_name_id[fn.upper()]
        ens_ids.append(e)
    keep_cols = [i for i, e in enumerate(ens_ids) if e is not None and e in median_dict]
    tok_ids = np.array([token_dict[ens_ids[i]] for i in keep_cols], dtype=np.int32)
    medians = np.array([float(median_dict[ens_ids[i]]) for i in keep_cols], dtype=np.float32)
    medians = np.where(medians > 0, medians, 1.0)

    X = adata.X[:, keep_cols]
    X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
    pad_id = int(token_dict["<pad>"])
    seqs = []
    indptr, indices, data = X.indptr, X.indices, X.data
    for i in range(X.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if e == s:
            seqs.append(np.array([pad_id], dtype=np.int32))
            continue
        cols = indices[s:e]
        vals = data[s:e].astype(np.float32)
        tot = vals.sum()
        if tot <= 0:
            seqs.append(np.array([pad_id], dtype=np.int32))
            continue
        norm_vals = (vals / tot * 10000.0) / medians[cols]
        order = np.argsort(-norm_vals)[:max_len]
        seqs.append(tok_ids[cols[order]].astype(np.int32))
    return seqs, len(keep_cols)


class SeqDS(Dataset):
    def __init__(self, seqs):
        self.seqs = seqs
    def __len__(self):
        return len(self.seqs)
    def __getitem__(self, i):
        return self.seqs[i]


@torch.no_grad()
def extract_v1(seqs, pad_id, batch_size=128):
    def collate_fn(batch):
        ml = max(len(s) for s in batch)
        ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
        msk = torch.zeros((len(batch), ml), dtype=torch.long)
        for i, s in enumerate(batch):
            l = len(s)
            ids[i, :l] = torch.from_numpy(s.astype(np.int64))
            msk[i, :l] = 1
        return ids, msk

    model = BertModel.from_pretrained(PRETRAINED_DIR, output_hidden_states=True).to(DEVICE)
    model.eval()
    dl = DataLoader(SeqDS(seqs), batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True)
    embs = []
    for ids, msk in dl:
        ids, msk = ids.to(DEVICE, non_blocking=True), msk.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model(input_ids=ids, attention_mask=msk).hidden_states[-2]
            m = msk.unsqueeze(-1).float()
            emb = (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        embs.append(emb.cpu().numpy().astype(np.float32))
    del model
    torch.cuda.empty_cache()
    E = np.concatenate(embs, axis=0)
    faiss.normalize_L2(E)
    return E


def eval_retrieval_exact_map(ref_emb, qry_emb, ref_ct, qry_ct, ref_ba=None, k=50):
    r = np.ascontiguousarray(ref_emb, dtype=np.float32)
    q = np.ascontiguousarray(qry_emb, dtype=np.float32)
    faiss.normalize_L2(r); faiss.normalize_L2(q)
    rt = torch.from_numpy(r).to(DEVICE, dtype=torch.float16)
    I_list = []
    with torch.no_grad():
        for s_i in range(0, len(q), 2048):
            qt = torch.from_numpy(q[s_i:s_i+2048]).to(DEVICE, dtype=torch.float16)
            _, top_i = torch.topk(qt @ rt.T, k, dim=1, largest=True, sorted=True)
            I_list.append(top_i.cpu().numpy())
    del rt; torch.cuda.empty_cache()
    I = np.concatenate(I_list, axis=0)
    ret_ct = ref_ct[I]
    matches = (ret_ct == qry_ct[:, None])
    N = len(qry_ct)
    all_lbls = np.unique(np.concatenate([qry_ct, ret_ct.ravel()]))
    lbl2i = {v: i for i, v in enumerate(all_lbls)}
    r_int = np.vectorize(lbl2i.get)(ret_ct).astype(np.int32)
    counts = np.zeros((N, len(all_lbls)), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(N), k), r_int.ravel()), 1)
    votes = all_lbls[np.argmax(counts, axis=1)]
    vote_acc = float((votes == qry_ct).mean())
    avg_acc = float(matches.mean())
    cum_hits = np.cumsum(matches, axis=1)
    ranks = np.arange(1, k + 1, dtype=np.float64)[None, :]
    n_hits = matches.sum(axis=1)
    map_val = float(np.where(n_hits > 0, ((cum_hits / ranks) * matches).sum(axis=1) / np.maximum(n_hits, 1), 0.0).mean())
    has_hit = matches.any(axis=1)
    first_hit = np.argmax(matches, axis=1)
    mrr = float(np.where(has_hit, 1.0 / (first_hit + 1.0), 0.0).mean())
    if ref_ba is None:
        ref_ba = np.full(len(ref_ct), "B0")
    ret_ba = ref_ba[I]
    res = evaluate_ranked_results(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=k, alpha=0.5)
    ndcg = float(res["ndcg_mean"])
    comp_acc = float(np.mean([vote_acc, avg_acc, map_val, mrr, ndcg]))
    qry_classes = sorted(set(qry_ct))
    macro_f1 = float(f1_score(qry_ct, votes, labels=qry_classes, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(qry_ct, votes))
    per_ct = {c: round(float((votes[qry_ct == c] == c).mean()), 4) for c in qry_classes}
    return {
        "n_query": int(N), "VoteAcc@50": round(vote_acc, 4), "AvgAcc@50": round(avg_acc, 4),
        "MAP@50": round(map_val, 4), "MRR@50": round(mrr, 4), "nDCG@50": round(ndcg, 4),
        "Acc_Composite": round(comp_acc, 4), "Macro_F1": round(macro_f1, 4),
        "Balanced_Acc": round(bal_acc, 4),
        "Norm_Entropy@50": round(float(res["normalized_entropy_mean"]), 4),
        "alpha_NDCG@50": round(float(res["alpha_ndcg_mean"]), 4),
        "per_ct_vote": per_ct,
    }


def main():
    token_dict = pickle.load(open(TOKEN_DICT_PATH, "rb"))
    gene_name_id = pickle.load(open(GENE_NAME_ID_PATH, "rb"))
    median_dict = pickle.load(open(MEDIAN_DICT_PATH, "rb"))
    pad_id = int(token_dict["<pad>"])

    merf = sc.read_h5ad(f"{BASE_M}/X5704ADHC.h5ad")
    sc_inh = sc.read_h5ad(f"{BASE_M}/sc_inhouse_25k.h5ad")
    y_ad = sc.read_h5ad(f"{BASE_M}/Yang_2022_Nature_AD.h5ad")
    y_no = sc.read_h5ad(f"{BASE_M}/Yang_2022_Nature_NO.h5ad")
    yang = ad.concat([y_ad, y_no], join="outer")
    yang = yang[yang.obs["celltype"].astype(str).isin(SHARED_7)].copy()

    ens2sym = dict(zip(sc_inh.var_names.astype(str), sc_inh.var["feature_name"].astype(str)))
    ens2sym.update(dict(zip(merf.var["ensembl_id"].astype(str), merf.var["feature_name"].astype(str))))
    gf104_dict = pickle.load(open(GF104_GENE_DICT_PATH, "rb"))
    for sym, eid in gf104_dict.items():
        if eid not in ens2sym:
            ens2sym[eid] = sym
    yang.var["ensembl_id"] = yang.var_names.astype(str)
    yang.var["feature_name"] = [ens2sym.get(e, e) for e in yang.var_names.astype(str)]

    def sym_indexed(a):
        b = a.copy()
        b.var_names = b.var["feature_name"].astype(str)
        b.var_names_make_unique()
        return b

    merf_s = sym_indexed(merf)
    inh_s = sym_indexed(sc_inh)
    yang_s = sym_indexed(yang)
    shared_sym_291 = yang_s.var_names.intersection(inh_s.var_names).intersection(merf_s.var_names)

    # Exact identical split (seed=42) as run_gpu0_merfish_and_scanvi.py!
    rng = np.random.default_rng(42)
    y_cts = yang.obs["celltype"].astype(str).to_numpy()
    idx_q, idx_r = [], []
    for c in sorted(SHARED_7):
        pos = np.where(y_cts == c)[0]
        rng.shuffle(pos)
        kq = min(len(pos) // 3, max(200, int(round(25000 * len(pos) / len(y_cts)))))
        kr = min(len(pos) - kq, max(500, int(round(40000 * len(pos) / len(y_cts)))))
        idx_q.extend(pos[:kq])
        idx_r.extend(pos[kq:kq+kr])
    yang_ref = yang[sorted(idx_r)].copy()
    sc_inh_panel = inh_s[:, shared_sym_291].copy()
    merf_panel = merf_s[:, shared_sym_291].copy()

    q_inh_ct = sc_inh.obs["celltype"].astype(str).to_numpy()
    q_merf_ct = merf.obs["celltype"].astype(str).to_numpy()
    yref_ct = yang_ref.obs["celltype"].astype(str).to_numpy()
    yref_ba = yang_ref.obs["orig.ident"].astype(str).to_numpy()

    s_yr, n_yr = map_and_tokenize_v1(yang_ref, token_dict, gene_name_id, median_dict)
    s_if, n_if = map_and_tokenize_v1(sc_inh, token_dict, gene_name_id, median_dict)
    s_ip, n_ip = map_and_tokenize_v1(sc_inh_panel, token_dict, gene_name_id, median_dict)
    s_mf, n_mf = map_and_tokenize_v1(merf_panel, token_dict, gene_name_id, median_dict)
    print(f"Mapped V1 genes: yang_ref={n_yr}, sc_inh_full={n_if}, sc_inh_291={n_ip}, merf_291={n_mf}", flush=True)

    e_yr = extract_v1(s_yr, pad_id)
    e_if = extract_v1(s_if, pad_id)
    e_ip = extract_v1(s_ip, pad_id)
    e_mf = extract_v1(s_mf, pad_id)

    rows = []
    for label, emb, ct in [
        ("sc_inhouse_Full", e_if, q_inh_ct),
        (f"sc_inhouse_panel_{len(shared_sym_291)}g", e_ip, q_inh_ct),
        ("ADHC1_MERFISH_295g", e_mf, q_merf_ct),
    ]:
        r = eval_retrieval_exact_map(e_yr, emb, yref_ct, ct, yref_ba, k=50)
        r.update({"setting": "Public_Yang40k_Ref", "model": "Geneformer-12L-30M", "query_condition": label})
        print(f"  [40k GF-V1] {label}: Comp={r['Acc_Composite']} Vote={r['VoteAcc@50']} BalAcc={r['Balanced_Acc']} F1={r['Macro_F1']}", flush=True)
        rows.append(r)

    pd.DataFrame(rows).to_csv(f"{OUT_M}/merfish_295_gf_v1_results.csv", index=False)
    json.dump(rows, open(f"{OUT_M}/merfish_295_gf_v1_results.json", "w"), indent=2)
    print("DONE: merfish_295_gf_v1_results.csv", flush=True)


if __name__ == "__main__":
    main()
