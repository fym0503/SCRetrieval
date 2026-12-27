import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, SequentialSampler
from sklearn.metrics import f1_score, balanced_accuracy_score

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
sys.path.insert(0, os.path.join(REPO_ROOT, "quantitative_metrics"))

from metrics import evaluate_ranked_results
t0 = time.time()
DEVICE = torch.device("cuda")

def eval_retrieval(ref_emb, qry_emb, ref_ct, qry_ct, ref_ba, k=50, return_votes=False):
    r = np.ascontiguousarray(ref_emb, dtype=np.float32)
    q = np.ascontiguousarray(qry_emb, dtype=np.float32)
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    rt = torch.from_numpy(r).to(DEVICE, dtype=torch.float32)
    I_list = []
    with torch.no_grad():
        for s_i in range(0, len(q), 1024):
            qt = torch.from_numpy(q[s_i:s_i+1024]).to(DEVICE, dtype=torch.float32)
            _, top_i = torch.topk(torch.matmul(qt, rt.T), k, dim=1, largest=True, sorted=True)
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
    ret_ba = ref_ba[I]
    res = evaluate_ranked_results(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=k, alpha=0.5)
    ndcg = float(res["ndcg_mean"])
    comp_acc = float(np.mean([vote_acc, avg_acc, map_val, mrr, ndcg]))
    qry_classes = sorted(set(qry_ct))
    macro_f1 = float(f1_score(qry_ct, votes, labels=qry_classes, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(qry_ct, votes))
    per_ct = {c: round(float((votes[qry_ct == c] == c).mean()), 4) for c in qry_classes}
    out = {
        "n_query": int(N), "VoteAcc@50": round(vote_acc, 4), "AvgAcc@50": round(avg_acc, 4),
        "MAP@50": round(map_val, 4), "MRR@50": round(mrr, 4), "nDCG@50": round(ndcg, 4),
        "Acc_Composite": round(comp_acc, 4), "Macro_F1": round(macro_f1, 4),
        "Balanced_Acc": round(bal_acc, 4),
        "Norm_Entropy@50": round(float(res["normalized_entropy_mean"]), 4),
        "alpha_NDCG@50": round(float(res["alpha_ndcg_mean"]), 4),
        "per_ct_vote": per_ct,
    }
    return (out, votes) if return_votes else out

print("[SYM291 GPU0] Loading 100k stratified atlas, 25k snRNA, ADHC1 MERFISH...", flush=True)
ref_100k = ad.read_h5ad(f"{OUT}/ref_100k_stratified.h5ad")
inh_25k = ad.read_h5ad(f"{OUT}/sc_inhouse_25k.h5ad")
mer = ad.read_h5ad(MER_H5)
shared_291 = json.load(open(f"{OUT}/meta_100k.json"))["shared_291"]

def sym_view(a):
    b = a.copy()
    b.var_names = b.var["feature_name"].astype(str)
    b.var_names_make_unique()
    return b

ref_291 = sym_view(ref_100k)[:, shared_291].copy()
inh_291 = sym_view(inh_25k)[:, shared_291].copy()
mer_291 = sym_view(mer)[:, shared_291].copy()
mer_295 = sym_view(mer)

ref100k_ct = ref_100k.obs["celltype"].astype(str).to_numpy()
ref100k_st = ref_100k.obs["Study"].astype(str).to_numpy()
q_inh_ct = inh_25k.obs["celltype"].astype(str).to_numpy()
q_mer_ct = mer.obs["celltype"].astype(str).to_numpy()
print(f"  Subsetted all to exact 291 genes ({time.time()-t0:.1f}s)", flush=True)

results = []

# ---- 1. SCimilarity (Symmetric 291g Ref) ----
print("\n[SYM291 1/2] SCimilarity v1 on Symmetric 291g 100k Reference...", flush=True)
with open(f"{SCIM_DIR}/gene_order.tsv") as f: gene_order = [l.strip() for l in f if l.strip()]
with open(f"{SCIM_DIR}/hyperparameters.json") as f: hp = json.load(f)

class Encoder(nn.Module):
    def __init__(self, n_genes, latent_dim=128, hidden_dim=(1024, 1024, 1024), dropout=0.5, input_dropout=0.4):
        super().__init__()
        modules = []
        dims = [n_genes] + list(hidden_dim)
        for i in range(len(hidden_dim)):
            dp = input_dropout if i == 0 else dropout
            modules.append(nn.Sequential(nn.Dropout(dp), nn.Linear(dims[i], dims[i+1]), nn.BatchNorm1d(dims[i+1]), nn.PReLU()))
        modules.append(nn.Linear(hidden_dim[-1], latent_dim))
        self.network = nn.Sequential(*modules)
    def forward(self, x):
        return F.normalize(self.network(x), p=2, dim=-1)

enc = Encoder(len(gene_order), hp.get("latent_dim", 128), hp.get("hidden_dim", [1024,1024,1024]), hp.get("dropout", 0.5), hp.get("input_dropout", 0.4))
ckpt = torch.load(f"{SCIM_DIR}/encoder.ckpt", map_location="cpu")
enc.load_state_dict(ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt, strict=True)
enc.cuda().eval()

def embed_scim(a_sym):
    X_in = a_sym.X.tocsr() if sp.issparse(a_sym.X) else sp.csr_matrix(a_sym.X)
    v2i = {g: i for i, g in enumerate(a_sym.var_names.astype(str))}
    src_idx, dst_idx = [], []
    for j, g in enumerate(gene_order):
        if g in v2i:
            src_idx.append(v2i[g]); dst_idx.append(j)
    X_sub = X_in[:, src_idx].tocoo()
    dst_arr = np.array(dst_idx, dtype=np.int32)
    X_al = sp.csr_matrix((X_sub.data.astype(np.float32), (X_sub.row, dst_arr[X_sub.col])), shape=(a_sym.n_obs, len(gene_order)))
    rs = np.asarray(X_al.sum(axis=1)).ravel()
    sc_v = np.where(rs > 0, 1e4 / np.maximum(rs, 1e-12), 0.0).astype(np.float32)
    X_al = sp.diags(sc_v) @ X_al
    X_al.data = np.log1p(X_al.data)
    embs = np.empty((a_sym.n_obs, 128), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, a_sym.n_obs, 2048):
            e = min(a_sym.n_obs, s + 2048)
            embs[s:e] = enc(torch.from_numpy(X_al[s:e].toarray()).cuda()).cpu().numpy()
    return embs, len(src_idx)

e_ref_s, mr = embed_scim(ref_291)
e_inh_s, mi = embed_scim(inh_291)
e_mer291_s, mm1 = embed_scim(mer_291)
e_mer295_s, mm2 = embed_scim(mer_295)
print(f"  [SCim sym291] matched: ref={mr}, inh={mi}, mer291={mm1}, mer295={mm2} ({time.time()-t0:.1f}s)", flush=True)

for qn, qe, qct in [("sc_inhouse_panel_291g", e_inh_s, q_inh_ct),
                    ("ADHC1_MERFISH_291g", e_mer291_s, q_mer_ct),
                    ("ADHC1_MERFISH_295g", e_mer295_s, q_mer_ct)]:
    r = eval_retrieval(e_ref_s, qe, ref100k_ct, qct, ref100k_st, k=50)
    r.update({"setting": "Stratified_100k_Sym291", "model": "SCimilarity", "query_condition": qn})
    print(f"  [Sym291 SCim ] {qn:22s}: Comp={r['Acc_Composite']:.4f} Vote={r['VoteAcc@50']:.4f} BalAcc={r['Balanced_Acc']:.4f} Oligo={r['per_ct_vote']['Oligodendrocyte']:.4f}", flush=True)
    results.append(r)

del enc, e_ref_s, e_inh_s, e_mer291_s, e_mer295_s
torch.cuda.empty_cache()

# ---- 2. scGPT-human (Symmetric 291g Ref) ----
print(f"\n[SYM291 2/2] scGPT-human on Symmetric 291g 100k Reference ({time.time()-t0:.1f}s)...", flush=True)
sys.path.insert(0, SCGPT_REPO_DIR)
from scgpt.tokenizer import GeneVocab
from scgpt.model import TransformerModel
from scgpt.data_collator import DataCollator
from scgpt.utils import load_pretrained

torch.manual_seed(42); np.random.seed(42)
SCGPT_DIR = SCGPT_CKPT_DIR
vocab = GeneVocab.from_file(f"{SCGPT_DIR}/vocab.json")
for s in ["<pad>", "<cls>", "<eoc>"]:
    if s not in vocab:
        vocab.append_token(s)
vocab.set_default_index(vocab["<pad>"])
with open(f"{SCGPT_DIR}/args.json") as f:
    cfg = json.load(f)

model = TransformerModel(
    ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"], d_hid=cfg["d_hid"],
    nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=1, vocab=vocab,
    dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
    do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
    explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False,
)
load_pretrained(model, torch.load(f"{SCGPT_DIR}/best_model.pt", map_location="cpu"), verbose=False)
model.cuda().eval()

collator = DataCollator(
    do_padding=True, pad_token_id=vocab[cfg["pad_token"]], pad_value=cfg["pad_value"],
    do_mlm=False, do_binning=True, max_length=1200, sampling=True, keep_first_n_tokens=1,
)
cls_id, pad_id, pad_val = vocab["<cls>"], vocab[cfg["pad_token"]], cfg["pad_value"]

class CSRScGPTDataset(Dataset):
    def __init__(self, X_csr, gene_ids):
        self.indptr, self.indices, self.data = X_csr.indptr, X_csr.indices, X_csr.data.astype(np.float32)
        self.n, self.gene_ids = X_csr.shape[0], gene_ids
    def __len__(self): return self.n
    def __getitem__(self, idx):
        s, e = self.indptr[idx], self.indptr[idx + 1]
        cols, vals = self.indices[s:e], self.data[s:e]
        pos = vals > 0; cols, vals = cols[pos], vals[pos]
        if len(vals) == 0:
            genes = np.array([cls_id, self.gene_ids[0]], dtype=np.int64)
            values = np.array([pad_val, 1e-10], dtype=np.float32)
        else:
            genes = np.empty(len(cols) + 1, dtype=np.int64); genes[0] = cls_id; genes[1:] = self.gene_ids[cols]
            values = np.empty(len(vals) + 1, dtype=np.float32); values[0] = pad_val; values[1:] = vals
        return {"id": idx, "genes": torch.from_numpy(genes), "expressions": torch.from_numpy(values)}

def embed_scgpt(a_sym, tag, bs=256):
    torch.manual_seed(42); np.random.seed(42)
    b = a_sym.copy()
    sc.pp.normalize_total(b, target_sum=1e4)
    sc.pp.log1p(b)
    in_v = [g in vocab for g in b.var_names.astype(str)]
    b = b[:, in_v].copy()
    gids = np.array([vocab[g] for g in b.var_names.astype(str)], dtype=np.int64)
    X_csr = b.X.tocsr() if sp.issparse(b.X) else sp.csr_matrix(b.X)
    ds = CSRScGPTDataset(X_csr, gids)
    dl = DataLoader(ds, batch_size=bs, sampler=SequentialSampler(ds), collate_fn=collator, num_workers=2, pin_memory=True)
    embs = np.empty((len(ds), cfg["embsize"]), dtype=np.float32)
    pos = 0
    ts = time.time()
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        for bi, batch in enumerate(dl):
            genes = batch["gene"].cuda(non_blocking=True)
            expr = batch["expr"].cuda(non_blocking=True)
            pad_mask = genes.eq(pad_id)
            out = model._encode(genes, expr, src_key_padding_mask=pad_mask, batch_labels=None)
            cls_emb = out[:, 0, :].float().cpu().numpy()
            cls_emb /= np.maximum(np.linalg.norm(cls_emb, axis=1, keepdims=True), 1e-12)
            embs[pos:pos+len(cls_emb)] = cls_emb
            pos += len(cls_emb)
    print(f"  [scGPT {tag:10s}] {pos}/{len(ds)} ({len(gids)} vocab genes, {time.time()-ts:.1f}s)", flush=True)
    return embs

e_ref_sg = embed_scgpt(ref_291, "ref_291g")
e_inh_sg = embed_scgpt(inh_291, "inh_291g")
e_mer291_sg = embed_scgpt(mer_291, "mer_291g")
e_mer295_sg = embed_scgpt(mer_295, "mer_295g")

for qn, qe, qct in [("sc_inhouse_panel_291g", e_inh_sg, q_inh_ct),
                    ("ADHC1_MERFISH_291g", e_mer291_sg, q_mer_ct),
                    ("ADHC1_MERFISH_295g", e_mer295_sg, q_mer_ct)]:
    r = eval_retrieval(e_ref_sg, qe, ref100k_ct, qct, ref100k_st, k=50)
    r.update({"setting": "Stratified_100k_Sym291", "model": "scGPT-human", "query_condition": qn})
    print(f"  [Sym291 scGPT] {qn:22s}: Comp={r['Acc_Composite']:.4f} Vote={r['VoteAcc@50']:.4f} BalAcc={r['Balanced_Acc']:.4f} Oligo={r['per_ct_vote']['Oligodendrocyte']:.4f}", flush=True)
    results.append(r)

json.dump(results, open(f"{OUT}/results_sym291_scim_scgpt.json", "w"), indent=2)
print(f"\n[SYM291 GPU0 DONE] Total elapsed: {time.time()-t0:.1f}s", flush=True)
