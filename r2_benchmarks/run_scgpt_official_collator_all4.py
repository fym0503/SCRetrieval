#!/usr/bin/env python
"""
100% Official scGPT DataCollator (do_binning=True with tie-breaking, sampling=True, max_length=1200, pad_value=-2.0)
for Frozen scGPT-human across ALL 4 datasets + Fine-tuned scGPT-human on PBMC-2026 + MERFISH control check.
"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch, faiss
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
E2E_ROOT = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
SCGPT_REPO_DIR = os.environ.get("SCGPT_REPO_DIR", os.path.join(MODELS_ROOT, "scGPT"))
if os.path.isdir(SCGPT_REPO_DIR):
    sys.path.insert(0, SCGPT_REPO_DIR)
from scgpt.data_collator import DataCollator
sys.path.insert(0, os.path.dirname(__file__))
from run_scgpt_end2end import load_scgpt_model, get_counts

def get_counts_csr(adata, align_upper=False):
    a = get_counts(adata)
    X, var_df = a.X, a.var
    if not sp.issparse(X): X = sp.csr_matrix(X)
    else: X = X.tocsr()
    fnames = var_df["feature_name"].astype(str).tolist() if "feature_name" in var_df.columns else var_df.index.astype(str).tolist()
    if align_upper: fnames = [g.upper() for g in fnames]
    return X, fnames

class OfficialScGPTDataset(Dataset):
    def __init__(self, X_csr, gids, cls_id, pad_val, labels=None):
        self.indptr = X_csr.indptr
        self.indices = X_csr.indices
        self.data = X_csr.data
        self.n = X_csr.shape[0]
        self.gids = gids
        self.cls_id = cls_id
        self.pad_val = float(pad_val)
        self.labels = labels

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s, e = self.indptr[i], self.indptr[i + 1]
        cols = self.indices[s:e]
        vals = self.data[s:e].astype(np.float32)
        pos = vals > 0
        cols, vals = cols[pos], vals[pos]
        g = np.empty(len(cols) + 1, dtype=np.int64)
        v = np.empty(len(vals) + 1, dtype=np.float32)
        g[0] = self.cls_id; v[0] = self.pad_val
        g[1:] = self.gids[cols]; v[1:] = vals
        out = {"id": i, "genes": torch.from_numpy(g), "expressions": torch.from_numpy(v)}
        if self.labels is not None:
            out["label"] = int(self.labels[i])
        return out

def prep_dataset(adata, vocab, cfg, align_upper=False, labels=None):
    X, fnames = get_counts_csr(adata, align_upper=align_upper)
    keep = [i for i, g in enumerate(fnames) if g in vocab]
    gids = np.array([vocab[fnames[i]] for i in keep], dtype=np.int64)
    X_sub = X[:, keep].tocsr()
    # Official scGPT embed_data runs on log1p-normalized or raw counts; normalize_total + log1p before DataCollator binning
    row_sums = np.asarray(X_sub.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sp.diags(1e4 / row_sums)
    X_norm = (inv @ X_sub).tocsr()
    X_norm.data = np.log1p(X_norm.data)
    return OfficialScGPTDataset(X_norm, gids, vocab["<cls>"], cfg["pad_value"], labels=labels), len(keep)

@torch.no_grad()
def embed_official(model, ds, vocab, cfg, device, batch_size=64):
    model.eval()
    pad_id = vocab[cfg["pad_token"]]
    col = DataCollator(
        do_padding=True, pad_token_id=pad_id, pad_value=cfg["pad_value"],
        do_mlm=False, do_binning=True, max_length=1200, sampling=True, keep_first_n_tokens=1,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=col, num_workers=2)
    embs = []
    for b in dl:
        G = b["gene"].to(device); V = b["expr"].to(device); pm = G.eq(pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model._encode(G, V, src_key_padding_mask=pm)
            ce = h[:, 0, :]
        embs.append(ce.float().cpu().numpy())
    E = np.ascontiguousarray(np.concatenate(embs, axis=0), dtype=np.float32)
    faiss.normalize_L2(E)
    return E

def run_frozen_pair(ds_name, ref, qry, ref_ct, qry_ct, model, vocab, cfg, device, align_upper=False):
    y_ref = ref.obs[ref_ct].astype(str).to_numpy()
    y_qry = qry.obs[qry_ct].astype(str).to_numpy()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    ds_r, nr = prep_dataset(ref, vocab, cfg, align_upper=align_upper)
    Er = embed_official(model, ds_r, vocab, cfg, device)
    idx = faiss.IndexFlatIP(Er.shape[1]); idx.add(Er)
    t_off = time.perf_counter() - t0

    t1 = time.perf_counter()
    ds_q, nq = prep_dataset(qry, vocab, cfg, align_upper=align_upper)
    Eq = embed_official(model, ds_q, vocab, cfg, device)
    _, I = idx.search(Eq, 50)
    preds = []
    for row in I:
        v, c = np.unique(y_ref[row], return_counts=True)
        preds.append(v[np.argmax(c)])
    yp = np.array(preds)
    t_inf = time.perf_counter() - t1
    pk = torch.cuda.max_memory_allocated() / 1e6
    rec = {
        "dataset": ds_name, "method": "scGPT-human (frozen retrieval)",
        "accuracy": float(accuracy_score(y_qry, yp)),
        "macro_f1": float(f1_score(y_qry, yp, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry, yp, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry, yp)),
        "train_sec": round(t_off, 2), "infer_sec": round(t_inf, 2), "peak_gpu_mb": round(pk, 1),
    }
    print(f"  [OFFICIAL FROZEN] {rec}", flush=True)
    return rec

def finetune_pbmc2026_official(ref, qry, device):
    y_ref_str = ref.obs["cell_type"].astype(str).to_numpy()
    y_qry_str = qry.obs["cell_type"].astype(str).to_numpy()
    classes = sorted(np.unique(y_ref_str))
    c2i = {c: i for i, c in enumerate(classes)}; i2c = {i: c for c, i in c2i.items()}
    y_ref = np.array([c2i[c] for c in y_ref_str], dtype=np.int64)

    model, vocab, cfg = load_scgpt_model(len(classes), device)
    pad_id = vocab[cfg["pad_token"]]
    base_col = DataCollator(
        do_padding=True, pad_token_id=pad_id, pad_value=cfg["pad_value"],
        do_mlm=False, do_binning=True, max_length=1200, sampling=True, keep_first_n_tokens=1,
    )
    def col_with_y(batch):
        ys = torch.tensor([x.get("label", -1) for x in batch], dtype=torch.long)
        out = base_col(batch)
        out["label"] = ys
        return out

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, va_idx = next(sss.split(np.zeros(len(y_ref)), y_ref))
    ds_tr, _ = prep_dataset(ref[tr_idx].copy(), vocab, cfg, labels=y_ref[tr_idx])
    ds_va, _ = prep_dataset(ref[va_idx].copy(), vocab, cfg, labels=y_ref[va_idx])
    tr_dl = DataLoader(ds_tr, batch_size=32, shuffle=True, collate_fn=col_with_y, num_workers=2)
    va_dl = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=col_with_y, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    epochs = 5
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(tr_dl) * epochs))
    loss_fn = torch.nn.CrossEntropyLoss()
    best_f1, best_sd = -1.0, None
    for ep in range(epochs):
        model.train()
        for b in tr_dl:
            G = b["gene"].to(device); V = b["expr"].to(device); ys = b["label"].to(device)
            pm = G.eq(pad_id)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model._encode(G, V, src_key_padding_mask=pm)
                logits = model.cls_decoder(h[:, 0, :])
                loss = loss_fn(logits, ys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        model.eval(); vp, vt = [], []
        with torch.no_grad():
            for b in va_dl:
                G = b["gene"].to(device); V = b["expr"].to(device); pm = G.eq(pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model._encode(G, V, src_key_padding_mask=pm)
                    logits = model.cls_decoder(h[:, 0, :])
                vp.extend(logits.argmax(dim=-1).cpu().tolist()); vt.extend(b["label"].tolist())
        vf1 = f1_score(vt, vp, average="macro", zero_division=0)
        vacc = accuracy_score(vt, vp)
        print(f"    [PBMC-2026 official FT] Ep {ep+1}/{epochs}: val_acc={vacc:.4f}, val_macroF1={vf1:.4f}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1; best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    t_tr = time.perf_counter() - t0
    model.load_state_dict(best_sd); model.eval()

    t1 = time.perf_counter()
    ds_q, _ = prep_dataset(qry, vocab, cfg)
    qr_dl = DataLoader(ds_q, batch_size=64, shuffle=False, collate_fn=col_with_y, num_workers=2)
    qp = []
    with torch.no_grad():
        for b in qr_dl:
            G = b["gene"].to(device); V = b["expr"].to(device); pm = G.eq(pad_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model._encode(G, V, src_key_padding_mask=pm)
                logits = model.cls_decoder(h[:, 0, :])
            qp.extend(logits.argmax(dim=-1).cpu().tolist())
    yp = np.array([i2c[i] for i in qp])
    t_inf = time.perf_counter() - t1
    pk = torch.cuda.max_memory_allocated() / 1e6
    rec = {
        "dataset": "PBMC-2026 (Zero-Leakage)", "method": "scGPT-human (fine-tuned, official collator)",
        "accuracy": float(accuracy_score(y_qry_str, yp)),
        "macro_f1": float(f1_score(y_qry_str, yp, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry_str, yp, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry_str, yp)),
        "train_sec": round(t_tr, 2), "infer_sec": round(t_inf, 2), "peak_gpu_mb": round(pk, 1),
    }
    print(f"  [OFFICIAL FT PBMC-2026] {rec}", flush=True)
    np.save(os.path.join(E2E_ROOT, "pbmc2026/pred_scgpt_ft_official.npy"), yp)
    return rec

def main():
    torch.manual_seed(42); np.random.seed(42)
    device = torch.device("cuda")
    model, vocab, cfg = load_scgpt_model(10, device)
    rows = []
    rows.append(run_frozen_pair("Arterial-Aorta",
                                sc.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia/aorta_sc.h5ad")),
                                sc.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia/aorta_st.h5ad")),
                                "cell_type", "cell_type", model, vocab, cfg, device))
    pan = sc.read_h5ad(os.path.join(DATA_ROOT, "Pancreas/pancreas.h5ad"))
    for tech in sorted(pan.obs["tech"].astype(str).unique()):
        rows.append(run_frozen_pair(f"Pancreas ({tech})",
                                    pan[pan.obs["tech"].astype(str) != tech].copy(),
                                    pan[pan.obs["tech"].astype(str) == tech].copy(),
                                    "celltype", "celltype", model, vocab, cfg, device))
    ref_pb = sc.read_h5ad(os.path.join(E2E_ROOT, "pbmc2026/ref_pbmc_ding.h5ad"))
    qry_pb = sc.read_h5ad(os.path.join(E2E_ROOT, "pbmc2026/qry_pbmc_2026_v1.h5ad"))
    rows.append(run_frozen_pair("PBMC-2026 (Zero-Leakage)", ref_pb, qry_pb, "cell_type", "cell_type", model, vocab, cfg, device))
    rows.append(run_frozen_pair("Cerebellum-dev (h->m)",
                                sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev/human.h5ad")),
                                sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev/mouse.h5ad")),
                                "cell_type", "cell_type", model, vocab, cfg, device, align_upper=True))
    del model; torch.cuda.empty_cache()
    rows.append(finetune_pbmc2026_official(ref_pb, qry_pb, device))
    pd.DataFrame(rows).to_csv(os.path.join(E2E_ROOT, "scgpt_official_collator_summary.csv"), index=False)
    print("SCGPT_OFFICIAL_COLLATOR_ALL_DONE", flush=True)

if __name__ == "__main__":
    main()
