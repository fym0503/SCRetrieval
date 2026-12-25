#!/usr/bin/env python
"""
Strictly zero-leakage end-to-end cell annotation with Geneformer-V2-104M:
  - Evaluates BOTH (a) Frozen Geneformer + FAISS Top-50 retrieval and
    (b) Task-specific Fine-tuned Geneformer (BertForSequenceClassification).
  - Model training, early stopping, and checkpoint selection use ONLY Reference cells
    (stratified 90/10 internal split of Reference; Query labels & cells are strictly held out).
  - Reports Accuracy, Macro-F1, Weighted-F1, Balanced Accuracy, offline train/index time,
    online inference time, and peak GPU VRAM.
"""
import os, sys, time, json, pickle, argparse
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertForSequenceClassification, BertModel, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
import faiss

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
GF_ROOT = os.environ.get("GENEFORMER_V2_DIR", os.path.join(MODELS_ROOT, "Geneformer"))
TOKEN_DICT_PATH = os.environ.get("GENEFORMER_TOKEN_DICT", os.path.join(GF_ROOT, "geneformer", "token_dictionary_gc104M.pkl"))
GENE_NAME_ID_PATH = os.environ.get("GENEFORMER_GENE_NAME_ID", os.path.join(GF_ROOT, "geneformer", "gene_name_id_dict_gc104M.pkl"))
MEDIAN_DICT_PATH = os.environ.get("GENEFORMER_MEDIAN_DICT", os.path.join(GF_ROOT, "geneformer", "gene_median_dictionary_gc104M.pkl"))
PRETRAINED_DIR = os.environ.get("GENEFORMER_PRETRAINED_DIR", os.path.join(GF_ROOT, "Geneformer-V2-104M"))

def get_raw_counts_matrix(adata):
    x = adata.X[:min(50, adata.n_obs)]
    if sp.issparse(x):
        x = x.toarray()
    is_int = np.allclose(x, np.round(x))
    if not is_int and adata.raw is not None:
        if adata.var_names.isin(adata.raw.var_names).all():
            return adata.raw[:, adata.var_names].X, adata.var
    return adata.X, adata.var

def map_genes_to_tokens(adata, token_dict, gene_name_id, median_dict):
    # Map each var index to Ensembl ID -> token_id & median
    var_names = adata.var_names.astype(str).tolist()
    feat_names = adata.var["feature_name"].astype(str).tolist() if "feature_name" in adata.var.columns else var_names
    ens_ids = []
    for vn, fn in zip(var_names, feat_names):
        vn_clean = vn.split(".")[0]
        if vn_clean in token_dict:
            ens_ids.append(vn_clean)
        elif fn in gene_name_id and gene_name_id[fn] in token_dict:
            ens_ids.append(gene_name_id[fn])
        elif fn.upper() in gene_name_id and gene_name_id[fn.upper()] in token_dict:
            ens_ids.append(gene_name_id[fn.upper()])
        else:
            ens_ids.append(None)
    keep_cols = [i for i, e in enumerate(ens_ids) if e is not None and e in median_dict]
    tok_ids = np.array([token_dict[ens_ids[i]] for i in keep_cols], dtype=np.int32)
    medians = np.array([float(median_dict[ens_ids[i]]) for i in keep_cols], dtype=np.float32)
    medians = np.where(medians > 0, medians, 1.0)
    return np.array(keep_cols, dtype=np.int32), tok_ids, medians

def tokenize_adata(adata, token_dict, gene_name_id, median_dict, max_len=1024):
    X, _ = get_raw_counts_matrix(adata)
    keep_cols, tok_ids, medians = map_genes_to_tokens(adata, token_dict, gene_name_id, median_dict)
    print(f"  Mapped {len(keep_cols)} / {adata.n_vars} genes to Geneformer-V2-104M vocabulary", flush=True)
    X_sub = X[:, keep_cols]
    if not sp.issparse(X_sub):
        X_sub = sp.csr_matrix(X_sub)
    else:
        X_sub = X_sub.tocsr()
    cls_id = token_dict["<cls>"]
    eos_id = token_dict["<eos>"]
    max_genes = max_len - 2
    seqs = []
    indptr, indices, data = X_sub.indptr, X_sub.indices, X_sub.data
    for i in range(X_sub.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if e == s:
            seqs.append(np.array([cls_id, eos_id], dtype=np.int32))
            continue
        cols = indices[s:e]
        vals = data[s:e].astype(np.float32)
        tot = vals.sum()
        if tot <= 0:
            seqs.append(np.array([cls_id, eos_id], dtype=np.int32))
            continue
        # Official Geneformer rank-value encoding: (counts / total * 10000) / gene_median
        norm_vals = (vals / tot * 10000.0) / medians[cols]
        order = np.argsort(-norm_vals)
        if len(order) > max_genes:
            order = order[:max_genes]
        seq = np.empty(len(order) + 2, dtype=np.int32)
        seq[0] = cls_id
        seq[1:-1] = tok_ids[cols[order]]
        seq[-1] = eos_id
        seqs.append(seq)
    return seqs

class CellTokenDataset(Dataset):
    def __init__(self, seqs, labels=None):
        self.seqs = seqs
        self.labels = labels
    def __len__(self):
        return len(self.seqs)
    def __getitem__(self, idx):
        if self.labels is not None:
            return self.seqs[idx], int(self.labels[idx])
        return self.seqs[idx], -1

def collate_fn(batch):
    seqs, labels = zip(*batch)
    max_l = max(len(s) for s in seqs)
    input_ids = torch.zeros((len(seqs), max_l), dtype=torch.long)
    attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
    for i, s in enumerate(seqs):
        l = len(s)
        input_ids[i, :l] = torch.from_numpy(s.astype(np.int64))
        attn_mask[i, :l] = 1
    return input_ids, attn_mask, torch.tensor(labels, dtype=torch.long)

@torch.no_grad()
def extract_frozen_embeddings(seqs, device, batch_size=64):
    model = BertModel.from_pretrained(PRETRAINED_DIR, output_hidden_states=True).to(device)
    model.eval()
    dl = DataLoader(CellTokenDataset(seqs), batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4)
    embs = []
    for ids, mask, _ in dl:
        ids, mask = ids.to(device), mask.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, attention_mask=mask)
            # Second-to-last layer mean pooling over non-pad tokens (official Geneformer EmbExtractor default)
            h = out.hidden_states[-2]
            m = mask.unsqueeze(-1).float()
            emb = (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        embs.append(emb.cpu().numpy().astype(np.float32))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(embs, axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_name", required=True)
    ap.add_argument("--ref_h5ad", required=True)
    ap.add_argument("--qry_h5ad", required=True)
    ap.add_argument("--ref_ct_col", default="cell_type")
    ap.add_argument("--qry_ct_col", default="cell_type")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_ref_cells", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    token_dict = pickle.load(open(TOKEN_DICT_PATH, "rb"))
    gene_name_id = pickle.load(open(GENE_NAME_ID_PATH, "rb"))
    median_dict = pickle.load(open(MEDIAN_DICT_PATH, "rb"))

    ref = ad.read_h5ad(args.ref_h5ad)
    qry = ad.read_h5ad(args.qry_h5ad)

    # Optional stratified subsample of huge references for fair compute budget (none needed if <= 60k)
    if ref.n_obs > args.max_ref_cells:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=args.max_ref_cells, random_state=args.seed)
        idx, _ = next(sss.split(np.zeros(ref.n_obs), ref.obs[args.ref_ct_col].astype(str)))
        ref = ref[idx].copy()

    y_ref_str = ref.obs[args.ref_ct_col].astype(str).to_numpy()
    y_qry_str = qry.obs[args.qry_ct_col].astype(str).to_numpy()
    classes = sorted(np.unique(y_ref_str))
    c2i = {c: i for i, c in enumerate(classes)}
    i2c = {i: c for c, i in c2i.items()}
    y_ref = np.array([c2i[c] for c in y_ref_str], dtype=np.int64)

    t_tok0 = time.perf_counter()
    print(f"[{args.dataset_name}] Tokenizing ref ({ref.n_obs}) & qry ({qry.n_obs})...", flush=True)
    ref_seqs = tokenize_adata(ref, token_dict, gene_name_id, median_dict, max_len=args.max_len)
    t_tok_ref = time.perf_counter() - t_tok0
    t_tok1 = time.perf_counter()
    qry_seqs = tokenize_adata(qry, token_dict, gene_name_id, median_dict, max_len=args.max_len)
    t_tok_qry = time.perf_counter() - t_tok1

    results = []

    # 1. Frozen Geneformer-V2-104M + FAISS Top-50 retrieval
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ref_emb = extract_frozen_embeddings(ref_seqs, device, batch_size=64)
    faiss.normalize_L2(ref_emb)
    index = faiss.IndexFlatIP(ref_emb.shape[1])
    index.add(ref_emb)
    t_off_zs = t_tok_ref + (time.perf_counter() - t0)

    t1 = time.perf_counter()
    qry_emb = extract_frozen_embeddings(qry_seqs, device, batch_size=64)
    faiss.normalize_L2(qry_emb)
    _, I = index.search(qry_emb, 50)
    votes = []
    for row in I:
        v, c = np.unique(y_ref_str[row], return_counts=True)
        votes.append(v[np.argmax(c)])
    y_pred_zs = np.array(votes)
    t_inf_zs = t_tok_qry + (time.perf_counter() - t1)
    peak_zs = torch.cuda.max_memory_allocated() / 1e6

    rec_zs = {
        "dataset": args.dataset_name,
        "method": "Geneformer-V2-104M (frozen retrieval)",
        "accuracy": float(accuracy_score(y_qry_str, y_pred_zs)),
        "macro_f1": float(f1_score(y_qry_str, y_pred_zs, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry_str, y_pred_zs, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry_str, y_pred_zs)),
        "train_sec": round(t_off_zs, 2),
        "infer_sec": round(t_inf_zs, 2),
        "peak_gpu_mb": round(peak_zs, 1),
    }
    print("FROZEN:", rec_zs, flush=True)
    results.append(rec_zs)
    np.save(f"{args.out_dir}/pred_geneformer_v2_frozen.npy", y_pred_zs)

    # 2. Task-specific Fine-tuned Geneformer-V2-104M (ZERO query leakage!)
    # Internal 90/10 stratified train/val split strictly within Reference
    vc = pd.Series(y_ref).value_counts()
    strat_y = np.where(pd.Series(y_ref).map(vc) >= 2, y_ref, -1)
    if (strat_y == -1).any():
        perm = np.random.permutation(len(y_ref))
        n_val = max(1, int(0.1 * len(y_ref)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=args.seed)
        tr_idx, val_idx = next(sss.split(np.zeros(len(y_ref)), y_ref))

    tr_ds = CellTokenDataset([ref_seqs[i] for i in tr_idx], y_ref[tr_idx])
    va_ds = CellTokenDataset([ref_seqs[i] for i in val_idx], y_ref[val_idx])
    qr_ds = CellTokenDataset(qry_seqs)

    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4)
    va_dl = DataLoader(va_ds, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=4)
    qr_dl = DataLoader(qr_ds, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=4)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = BertForSequenceClassification.from_pretrained(PRETRAINED_DIR, num_labels=len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(tr_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    for ep in range(args.epochs):
        model.train()
        for ids, mask, lab in tr_dl:
            ids, mask, lab = ids.to(device), mask.to(device), lab.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = loss_fn(logits, lab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        # Evaluate strictly on internal Reference val split
        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for ids, mask, lab in va_dl:
                ids, mask = ids.to(device), mask.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids, attention_mask=mask).logits
                vp.extend(logits.argmax(dim=-1).cpu().tolist())
                vt.extend(lab.tolist())
        val_acc = accuracy_score(vt, vp)
        val_f1 = f1_score(vt, vp, average="macro", zero_division=0)
        print(f"  Epoch {ep+1}/{args.epochs}: ref_val_acc={val_acc:.4f}, ref_val_macroF1={val_f1:.4f}", flush=True)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    t_train_ft = t_tok_ref + (time.perf_counter() - t0)
    model.load_state_dict(best_state)
    model.eval()

    t1 = time.perf_counter()
    qp = []
    with torch.no_grad():
        for ids, mask, _ in qr_dl:
            ids, mask = ids.to(device), mask.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            qp.extend(logits.argmax(dim=-1).cpu().tolist())
    y_pred_ft = np.array([i2c[i] for i in qp])
    t_inf_ft = t_tok_qry + (time.perf_counter() - t1)
    peak_ft = torch.cuda.max_memory_allocated() / 1e6

    rec_ft = {
        "dataset": args.dataset_name,
        "method": "Geneformer-V2-104M (fine-tuned)",
        "accuracy": float(accuracy_score(y_qry_str, y_pred_ft)),
        "macro_f1": float(f1_score(y_qry_str, y_pred_ft, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry_str, y_pred_ft, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry_str, y_pred_ft)),
        "train_sec": round(t_train_ft, 2),
        "infer_sec": round(t_inf_ft, 2),
        "peak_gpu_mb": round(peak_ft, 1),
    }
    print("FINETUNED:", rec_ft, flush=True)
    results.append(rec_ft)
    np.save(f"{args.out_dir}/pred_geneformer_v2_ft.npy", y_pred_ft)
    pd.DataFrame(results).to_csv(f"{args.out_dir}/geneformer_results.csv", index=False)
    print("DONE_GENEFORMER_FT", flush=True)

if __name__ == "__main__":
    main()
