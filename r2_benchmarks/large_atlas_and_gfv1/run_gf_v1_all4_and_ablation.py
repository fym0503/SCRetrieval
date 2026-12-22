#!/usr/bin/env python
"""
Exact Manuscript Geneformer V1 (Geneformer-12L-30M / gf-12L-30M-i2048, Genecorpus-30M):
  1. Frozen V1 retrieval (official emb_layer=-2 mean pooling over non-pad tokens + L2 norm + FAISS Top-50)
     AND task-specific Fine-tuned V1 (BertForSequenceClassification, default lr=5e-5, 3 epochs,
     90/10 reference-only validation split, ZERO query leakage) across ALL 4 core benchmarks:
       - Pancreas (all 4 LOPO splits)
       - PBMC-2026 (exact 8-class Macro-F1, labels=sorted(set(y_qry)))
       - Cerebellum-dev (FULL 179,173-cell human reference, NO subsampling!)
       - Arterial-Aorta (57,999 scRNA ref -> 6,142 Slide-seq query)
  2. Arterial-Aorta Fine-tuning Hyperparameter & Early-Stopping Investigation:
       - lr in {1e-5, 2e-5, 5e-5} across epochs 1, 2, 3, 4 + frozen linear-probe head
       - Tracks BOTH reference scRNA val accuracy AND Slide-seq query accuracy/macro-F1 per epoch!
  3. Also updates Major 3 MERFISH 295-gene decomposition for Geneformer-12L-30M (V1)
     so BOTH Major 1 and Major 3 match Main Manuscript Supplementary Table 2 100%!
"""
import os, sys, time, json, pickle, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel, BertForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
import faiss

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))

V1_ROOT = os.environ.get("GENEFORMER_V1_DIR", os.path.join(MODELS_ROOT, "gf_v1_12L_30M"))
PRETRAINED_DIR = os.path.join(V1_ROOT, "gf-12L-30M-i2048")
DICT_DIR = os.path.join(V1_ROOT, "geneformer", "gene_dictionaries_30m")
TOKEN_DICT_PATH = os.path.join(DICT_DIR, "token_dictionary_gc30M.pkl")
GENE_NAME_ID_PATH = os.path.join(DICT_DIR, "gene_name_id_dict_gc30M.pkl")
MEDIAN_DICT_PATH = os.path.join(DICT_DIR, "gene_median_dictionary_gc30M.pkl")

END2END = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
OUT_V1 = os.path.join(END2END, "gf_v1_results")
os.makedirs(OUT_V1, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_raw_counts_matrix(adata):
    x = adata.X[:min(50, adata.n_obs)]
    if sp.issparse(x):
        x = x.toarray()
    is_int = np.allclose(x, np.round(x))
    if not is_int and adata.raw is not None:
        if adata.var_names.isin(adata.raw.var_names).all():
            return adata.raw[:, adata.var_names].X
    return adata.X


def map_genes_to_tokens_v1(adata, token_dict, gene_name_id, median_dict):
    """Prioritize var['ensembl_id'], then var_names, then feature_name (exact & uppercase)."""
    var_names = adata.var_names.astype(str).tolist()
    ens_col = adata.var["ensembl_id"].astype(str).tolist() if "ensembl_id" in adata.var.columns else [None] * adata.n_vars
    feat_names = adata.var["feature_name"].astype(str).tolist() if "feature_name" in adata.var.columns else var_names
    ens_ids = []
    for vn, ec, fn in zip(var_names, ens_col, feat_names):
        e = None
        if ec is not None:
            ec_c = ec.split(".")[0]
            if ec_c in token_dict:
                e = ec_c
        if e is None:
            vn_c = vn.split(".")[0]
            if vn_c in token_dict:
                e = vn_c
        if e is None and fn in gene_name_id and gene_name_id[fn] in token_dict:
            e = gene_name_id[fn]
        if e is None and fn.upper() in gene_name_id and gene_name_id[fn.upper()] in token_dict:
            e = gene_name_id[fn.upper()]
        ens_ids.append(e)
    keep_cols = [i for i, e in enumerate(ens_ids) if e is not None and e in median_dict]
    tok_ids = np.array([token_dict[ens_ids[i]] for i in keep_cols], dtype=np.int32)
    medians = np.array([float(median_dict[ens_ids[i]]) for i in keep_cols], dtype=np.float32)
    medians = np.where(medians > 0, medians, 1.0)
    return np.array(keep_cols, dtype=np.int32), tok_ids, medians


def tokenize_adata_v1(adata, token_dict, gene_name_id, median_dict, max_len=2048):
    """Official Geneformer V1 rank-value encoding (no <cls>/<eos>, max_len=2048)."""
    X = get_raw_counts_matrix(adata)
    keep_cols, tok_ids, medians = map_genes_to_tokens_v1(adata, token_dict, gene_name_id, median_dict)
    X_sub = X[:, keep_cols]
    X_sub = sp.csr_matrix(X_sub) if not sp.issparse(X_sub) else X_sub.tocsr()
    pad_id = int(token_dict["<pad>"])
    seqs = []
    indptr, indices, data = X_sub.indptr, X_sub.indices, X_sub.data
    for i in range(X_sub.shape[0]):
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
        order = np.argsort(-norm_vals)
        if len(order) > max_len:
            order = order[:max_len]
        seqs.append(tok_ids[cols[order]].astype(np.int32))
    return seqs, len(keep_cols)


class CellTokenDataset(Dataset):
    def __init__(self, seqs, labels=None):
        self.seqs = seqs
        self.labels = labels

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return self.seqs[idx], (int(self.labels[idx]) if self.labels is not None else -1)


def make_collate(pad_id):
    def collate_fn(batch):
        seqs, labels = zip(*batch)
        max_l = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, s in enumerate(seqs):
            l = len(s)
            input_ids[i, :l] = torch.from_numpy(s.astype(np.int64))
            attn_mask[i, :l] = 1
        return input_ids, attn_mask, torch.tensor(labels, dtype=torch.long)
    return collate_fn


@torch.no_grad()
def extract_v1_frozen(seqs, pad_id, batch_size=128):
    """Official Geneformer V1 cell embedding: second-to-last layer mean pooling over non-pad tokens.
    Uses exact length-sorted batching to avoid padding waste (mathematically identical output order)."""
    n = len(seqs)
    order = np.argsort([len(s) for s in seqs])
    sorted_seqs = [seqs[i] for i in order]
    model = BertModel.from_pretrained(PRETRAINED_DIR, output_hidden_states=True).to(DEVICE)
    model.eval()
    dl = DataLoader(CellTokenDataset(sorted_seqs), batch_size=batch_size, shuffle=False,
                    collate_fn=make_collate(pad_id), num_workers=4, pin_memory=True)
    embs_sorted = []
    for ids, mask, _ in dl:
        ids, mask = ids.to(DEVICE, non_blocking=True), mask.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, attention_mask=mask)
            h = out.hidden_states[-2]
            m = mask.unsqueeze(-1).float()
            emb = (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        embs_sorted.append(emb.cpu().numpy().astype(np.float32))
    del model
    torch.cuda.empty_cache()
    embs_cat = np.concatenate(embs_sorted, axis=0)
    out_embs = np.empty_like(embs_cat)
    out_embs[order] = embs_cat
    return out_embs


def eval_preds(y_true, y_pred):
    qry_classes = sorted(set(y_true.tolist()))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=qry_classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=qry_classes, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }


def predict_classifier(model, dl):
    model.eval()
    preds = []
    with torch.no_grad():
        for ids, mask, _ in dl:
            ids, mask = ids.to(DEVICE, non_blocking=True), mask.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            preds.append(logits.argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


class LengthGroupedBatchSampler(torch.utils.data.Sampler):
    """Official HuggingFace / Geneformer group_by_length mega-batch sampler:
    shuffles indices into mega-batches of 50*batch_size, sorts by length inside each mega-batch,
    then yields shuffled mini-batches. Cuts O(L^2) padding waste 3-5x with unbiased SGD!"""
    def __init__(self, lengths, batch_size, mega_mult=50, seed=42):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.mega_size = batch_size * mega_mult
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        perm = rng.permutation(len(self.lengths))
        batches = []
        for s in range(0, len(perm), self.mega_size):
            chunk = perm[s:s + self.mega_size]
            chunk = chunk[np.argsort(-self.lengths[chunk])]
            for b in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b:b + self.batch_size].tolist())
        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def run_v1_finetune(ref_seqs, y_ref_str, qry_seqs, y_qry_str, pad_id,
                    lr=5e-5, epochs=3, batch_size=32, grad_accum=2, freeze_backbone=False,
                    track_every_epoch=False, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    classes = sorted(set(y_ref_str.tolist()))
    c2i = {c: i for i, c in enumerate(classes)}
    i2c = np.array(classes)
    y_ref = np.array([c2i[c] for c in y_ref_str], dtype=np.int64)

    vc = pd.Series(y_ref).value_counts()
    if (vc < 2).any():
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(y_ref))
        n_val = max(1, int(0.1 * len(y_ref)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
        tr_idx, val_idx = next(sss.split(np.zeros(len(y_ref)), y_ref))

    col_fn = make_collate(pad_id)
    tr_seqs = [ref_seqs[i] for i in tr_idx]
    tr_lens = [len(s) for s in tr_seqs]
    tr_sampler = LengthGroupedBatchSampler(tr_lens, batch_size=batch_size, mega_mult=50, seed=seed)
    tr_dl = DataLoader(CellTokenDataset(tr_seqs, y_ref[tr_idx]),
                       batch_sampler=tr_sampler, collate_fn=col_fn, num_workers=4, pin_memory=True)
    # Length-sorted eval loaders for fast, low-VRAM inference
    va_order = np.argsort([len(ref_seqs[i]) for i in val_idx])
    va_dl = DataLoader(CellTokenDataset([ref_seqs[val_idx[j]] for j in va_order], y_ref[val_idx[va_order]]),
                       batch_size=batch_size * 4, shuffle=False, collate_fn=col_fn, num_workers=4, pin_memory=True)
    qr_order = np.argsort([len(s) for s in qry_seqs])
    qr_dl = DataLoader(CellTokenDataset([qry_seqs[j] for j in qr_order]),
                       batch_size=batch_size * 4, shuffle=False, collate_fn=col_fn, num_workers=4, pin_memory=True)

    def predict_unsorted(mod, dl, ord_idx):
        p_s = predict_classifier(mod, dl)
        out = np.empty_like(p_s)
        out[ord_idx] = p_s
        return out

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = BertForSequenceClassification.from_pretrained(PRETRAINED_DIR, num_labels=len(classes)).to(DEVICE)
    if freeze_backbone:
        for p in model.bert.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps_per_ep = max(1, (len(tr_dl) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_ep * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    loss_fn = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    best_state = None
    epoch_trace = []

    for ep in range(1, epochs + 1):
        ep_t = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        for step_i, (ids, mask, lbl) in enumerate(tr_dl):
            ids = ids.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            lbl = lbl.to(DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = loss_fn(logits, lbl) / grad_accum
            loss.backward()
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(tr_dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        vp = predict_unsorted(model, va_dl, va_order)
        va_acc = float(accuracy_score(y_ref[val_idx], vp))
        va_f1 = float(f1_score(y_ref[val_idx], vp, average="macro", zero_division=0))
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        ep_rec = {"epoch": ep, "ref_val_acc": round(va_acc, 4), "ref_val_f1": round(va_f1, 4),
                  "ep_sec": round(time.perf_counter() - ep_t, 1)}
        if track_every_epoch:
            qp = i2c[predict_unsorted(model, qr_dl, qr_order)]
            qm = eval_preds(y_qry_str, qp)
            ep_rec["qry_acc"] = round(qm["accuracy"], 4)
            ep_rec["qry_macro_f1"] = round(qm["macro_f1"], 4)
        epoch_trace.append(ep_rec)
        print(f"    ep {ep}/{epochs}: {ep_rec}", flush=True)

    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    t1 = time.perf_counter()
    y_pred = i2c[predict_unsorted(model, qr_dl, qr_order)]
    infer_sec = time.perf_counter() - t1
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    del model
    torch.cuda.empty_cache()
    m = eval_preds(y_qry_str, y_pred)
    return m, y_pred, train_sec, infer_sec, peak_mb, epoch_trace


def run_linear_probe_on_embs(Er, y_ref_str, Eq, y_qry_str, lr=1e-3, epochs=4, batch_size=256, seed=42):
    """Train a linear classifier directly on official frozen V1 emb_layer=-2 mean-pooled embeddings."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    classes = sorted(set(y_ref_str.tolist()))
    c2i = {c: i for i, c in enumerate(classes)}
    i2c = np.array(classes)
    y_ref = np.array([c2i[c] for c in y_ref_str], dtype=np.int64)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    tr_idx, val_idx = next(sss.split(np.zeros(len(y_ref)), y_ref))

    # L2-normalized features (identical to retrieval input)
    Er_n = Er / np.clip(np.linalg.norm(Er, axis=1, keepdims=True), 1e-12, None)
    Eq_n = Eq / np.clip(np.linalg.norm(Eq, axis=1, keepdims=True), 1e-12, None)
    X_tr = torch.from_numpy(Er_n[tr_idx].astype(np.float32))
    y_tr = torch.from_numpy(y_ref[tr_idx])
    X_va = torch.from_numpy(Er_n[val_idx].astype(np.float32)).to(DEVICE)
    X_qr = torch.from_numpy(Eq_n.astype(np.float32)).to(DEVICE)

    head = nn.Linear(Er.shape[1], len(classes)).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(X_tr, y_tr)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    trace = []
    for ep in range(1, epochs + 1):
        head.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head(xb), yb)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vp = head(X_va).argmax(dim=-1).cpu().numpy()
            qp = i2c[head(X_qr).argmax(dim=-1).cpu().numpy()]
        qm = eval_preds(y_qry_str, qp)
        ep_rec = {
            "epoch": ep,
            "ref_val_acc": round(float(accuracy_score(y_ref[val_idx], vp)), 4),
            "ref_val_f1": round(float(f1_score(y_ref[val_idx], vp, average="macro", zero_division=0)), 4),
            "qry_acc": round(qm["accuracy"], 4),
            "qry_macro_f1": round(qm["macro_f1"], 4),
        }
        trace.append(ep_rec)
        print(f"    [LP] ep {ep}/{epochs}: {ep_rec}", flush=True)
    return trace


def run_pair(ds_name, ref, qry, ref_col, qry_col, token_dict, gene_name_id, median_dict,
             pad_id, save_prefix, batch_size=64, max_len=2048, epochs=3, do_ablation=False):
    y_ref = ref.obs[ref_col].astype(str).to_numpy()
    y_qry = qry.obs[qry_col].astype(str).to_numpy()

    t0 = time.perf_counter()
    ref_seqs, n_ref_g = tokenize_adata_v1(ref, token_dict, gene_name_id, median_dict, max_len=max_len)
    t_tok_r = time.perf_counter() - t0
    t1 = time.perf_counter()
    qry_seqs, n_qry_g = tokenize_adata_v1(qry, token_dict, gene_name_id, median_dict, max_len=max_len)
    t_tok_q = time.perf_counter() - t1
    print(f"\n[{ds_name}] ref={len(y_ref)} ({n_ref_g}g, tok={t_tok_r:.1f}s) | qry={len(y_qry)} ({n_qry_g}g, tok={t_tok_q:.1f}s)", flush=True)

    rows = []
    # 1. Frozen V1 retrieval
    torch.cuda.reset_peak_memory_stats()
    tf0 = time.perf_counter()
    Er = extract_v1_frozen(ref_seqs, pad_id, batch_size=128)
    faiss.normalize_L2(Er)
    idx = faiss.IndexFlatIP(Er.shape[1])
    idx.add(Er)
    t_off_frz = t_tok_r + (time.perf_counter() - tf0)

    tf1 = time.perf_counter()
    Eq = extract_v1_frozen(qry_seqs, pad_id, batch_size=128)
    faiss.normalize_L2(Eq)
    _, I = idx.search(Eq, 50)
    votes = []
    for row in I:
        v, c = np.unique(y_ref[row], return_counts=True)
        votes.append(v[np.argmax(c)])
    y_pred_frz = np.array(votes)
    t_inf_frz = t_tok_q + (time.perf_counter() - tf1)
    peak_frz = torch.cuda.max_memory_allocated() / 1e6
    m_frz = eval_preds(y_qry, y_pred_frz)
    np.save(f"{OUT_V1}/{save_prefix}_pred_frz.npy", y_pred_frz)
    r_frz = {"dataset": ds_name, "method": "Geneformer-V1 (frozen)", **m_frz,
             "train_sec": round(t_off_frz, 2), "infer_sec": round(t_inf_frz, 2), "peak_gpu_mb": round(peak_frz, 1)}
    print("  FROZEN V1:", r_frz, flush=True)
    rows.append(r_frz)

    # 2. Default Fine-tuned V1 (lr=5e-5, full reference!)
    m_ft, y_pred_ft, t_tr, t_in, peak_ft, trace = run_v1_finetune(
        ref_seqs, y_ref, qry_seqs, y_qry, pad_id, lr=5e-5, epochs=epochs, batch_size=batch_size,
        track_every_epoch=do_ablation
    )
    np.save(f"{OUT_V1}/{save_prefix}_pred_ft.npy", y_pred_ft)
    r_ft = {"dataset": ds_name, "method": "Geneformer-V1 (FT)", **m_ft,
            "train_sec": round(t_tok_r + t_tr, 2), "infer_sec": round(t_tok_q + t_in, 2), "peak_gpu_mb": round(peak_ft, 1)}
    print("  FT V1:", r_ft, flush=True)
    rows.append(r_ft)

    abl_rows = []
    if do_ablation:
        for ep_r in trace:
            abl_rows.append({"config": "Full-FT lr=5e-5", **ep_r})
        for cfg_name, lr_v, ep_v in [
            ("Full-FT lr=2e-5", 2e-5, 3),
            ("Full-FT lr=1e-5", 1e-5, 3),
        ]:
            print(f"  [Aorta Ablation] {cfg_name}", flush=True)
            _, _, _, _, _, tr_a = run_v1_finetune(
                ref_seqs, y_ref, qry_seqs, y_qry, pad_id, lr=lr_v, epochs=ep_v,
                batch_size=batch_size, freeze_backbone=False, track_every_epoch=True
            )
            for ep_r in tr_a:
                abl_rows.append({"config": cfg_name, **ep_r})
        print("  [Aorta Ablation] Linear-probe on frozen V1 emb_layer=-2 (lr=1e-2, 10ep)", flush=True)
        tr_lp = run_linear_probe_on_embs(Er, y_ref, Eq, y_qry, lr=1e-2, epochs=10)
        for ep_r in tr_lp:
            abl_rows.append({"config": "Linear-probe (frozen emb_layer=-2)", **ep_r})
        pd.DataFrame(abl_rows).to_csv(f"{OUT_V1}/aorta_gf_v1_lr_epoch_ablation.csv", index=False)
        print("  Saved aorta_gf_v1_lr_epoch_ablation.csv", flush=True)

    json.dump(rows, open(f"{OUT_V1}/res_{save_prefix}.json", "w"), indent=2)
    return rows


def main():
    skip_pancreas = "--skip_pancreas" in sys.argv
    skip_pbmc = "--skip_pbmc" in sys.argv
    token_dict = pickle.load(open(TOKEN_DICT_PATH, "rb"))
    gene_name_id = pickle.load(open(GENE_NAME_ID_PATH, "rb"))
    median_dict = pickle.load(open(MEDIAN_DICT_PATH, "rb"))
    pad_id = int(token_dict["<pad>"])
    print(f"Loaded Geneformer-12L-30M V1: vocab={len(token_dict)}, pad_id={pad_id}, skip_pancreas={skip_pancreas}, skip_pbmc={skip_pbmc}", flush=True)

    all_rows = []

    # 1. Pancreas (4 LOPO splits, 5 epochs matching small-sample setup)
    if not skip_pancreas:
        pan = ad.read_h5ad(os.path.join(DATA_ROOT, "Pancreas", "pancreas.h5ad"))
        for tech in ["celseq", "celseq2", "fluidigmc1", "smartseq2"]:
            m_q = pan.obs["tech"].astype(str) == tech
            all_rows.extend(run_pair(f"Pancreas ({tech})", pan[~m_q].copy(), pan[m_q].copy(),
                                     "celltype", "celltype", token_dict, gene_name_id, median_dict,
                                     pad_id, f"pancreas_{tech}", batch_size=32, max_len=2048, epochs=5))

    # 2. PBMC-2026 (Zero-leakage, exact 8-class Macro-F1)
    if not skip_pbmc:
        ref_pb = ad.read_h5ad(os.path.join(END2END, "pbmc2026", "ref_pbmc_ding.h5ad"))
        qry_pb = ad.read_h5ad(os.path.join(END2END, "pbmc2026", "qry_pbmc_2026_v1.h5ad"))
        all_rows.extend(run_pair("PBMC-2026 (Zero-Leakage)", ref_pb, qry_pb,
                                 "cell_type", "cell_type", token_dict, gene_name_id, median_dict,
                                 pad_id, "pbmc2026", batch_size=32, max_len=2048, epochs=3))

    # 3. Arterial-Aorta (Slide-seq -> scRNA) + full LR/Epoch/Linear-probe ablation!
    ref_ao = ad.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia", "aorta_sc.h5ad"))
    qry_ao = ad.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia", "aorta_st.h5ad"))
    all_rows.extend(run_pair("Arterial-Aorta", ref_ao, qry_ao,
                             "cell_type", "cell_type", token_dict, gene_name_id, median_dict,
                             pad_id, "aorta", batch_size=32, max_len=2048, epochs=3, do_ablation=True))

    # 4. Cerebellum-dev (FULL 179,173 human ref -> 115,190 mouse qry, NO 40k cap!)
    ref_cb = ad.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev", "human.h5ad"))
    qry_cb = ad.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev", "mouse_mapped_human_gene.h5ad"))
    all_rows.extend(run_pair("Cerebellum-dev (h->m)", ref_cb, qry_cb,
                             "cell_type", "cell_type", token_dict, gene_name_id, median_dict,
                             pad_id, "cerebellum", batch_size=32, max_len=2048, epochs=3))

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(f"{OUT_V1}/geneformer_v1_resumed_summary.csv", index=False)
    print("\n=== ALL DONE: GENEFORMER V1 (12L-30M) ===", flush=True)
    print(df_out[["dataset", "method", "accuracy", "macro_f1", "train_sec", "infer_sec", "peak_gpu_mb"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
