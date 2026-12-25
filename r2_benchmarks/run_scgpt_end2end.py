#!/usr/bin/env python
"""
Strictly zero-leakage end-to-end cell annotation with scGPT-human (51M):
  - Evaluates BOTH:
      (a) Frozen scGPT-human + FAISS Top-50 retrieval
      (b) Task-specific Fine-tuned scGPT-human (backbone + 3-layer ClsDecoder)
  - Model training, HVG selection, binning, early stopping, and checkpoint selection
    use ONLY Reference cells (internal stratified 90/10 Reference split; Query held out).
  - Official scGPT preprocessing: normalize_total(1e4), log1p, 51-bin quantile expression binning per cell.
"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
E2E_ROOT = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
SCGPT_REPO_DIR = os.environ.get("SCGPT_REPO_DIR", os.path.join(MODELS_ROOT, "scGPT"))
if os.path.isdir(SCGPT_REPO_DIR):
    sys.path.insert(0, SCGPT_REPO_DIR)

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
import faiss
from scgpt.model import TransformerModel

SCGPT_DIR = os.environ.get("SCGPT_CKPT_DIR", os.path.join(MODELS_ROOT, "scGPT-human"))

def get_counts(a):
    a = a.copy()
    x = a.X[:min(50, a.n_obs)]
    if sp.issparse(x): x = x.toarray()
    if not np.allclose(x, np.round(x)) and a.raw is not None and a.var_names.isin(a.raw.var_names).all():
        a.X = a.raw[:, a.var_names].X.copy()
    return a

def tokenize_scgpt(adata, vocab, max_len=1200, n_bins=51, align_upper=False):
    a = get_counts(adata)
    if "feature_name" in a.var.columns:
        syms = a.var["feature_name"].astype(str).tolist()
    else:
        syms = a.var_names.astype(str).tolist()
    if align_upper:
        syms = [s.upper() for s in syms]
    # Normalize log1p if counts
    x0 = a.X[:min(50, a.n_obs)]
    if sp.issparse(x0): x0 = x0.toarray()
    if np.allclose(x0, np.round(x0)) or float(np.nanmax(x0)) > 50.0:
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    keep_cols, gids = [], []
    for i, s in enumerate(syms):
        if s in vocab:
            keep_cols.append(i); gids.append(vocab[s])
        elif s.upper() in vocab:
            keep_cols.append(i); gids.append(vocab[s.upper()])
    gids = np.array(gids, dtype=np.int32)
    X = a.X[:, keep_cols]
    X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)
    print(f"  scGPT matched {len(keep_cols)} / {a.n_vars} genes in vocab", flush=True)

    cls_id = vocab["<cls>"]
    max_g = max_len - 1
    rng = np.random.default_rng(42)
    indptr, indices, data = X.indptr, X.indices, X.data
    seqs_g, seqs_v = [], []
    for i in range(X.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if e == s:
            seqs_g.append(np.array([cls_id], dtype=np.int32))
            seqs_v.append(np.array([0.0], dtype=np.float32))
            continue
        cols = indices[s:e]
        vals = data[s:e].astype(np.float32)
        pos = vals > 0
        cols, vals = cols[pos], vals[pos]
        if len(vals) == 0:
            seqs_g.append(np.array([cls_id], dtype=np.int32))
            seqs_v.append(np.array([0.0], dtype=np.float32))
            continue
        # Official scGPT per-cell quantile binning into 1..(n_bins-1)
        if len(vals) > 1 and vals.max() > vals.min():
            bins = np.quantile(vals, np.linspace(0, 1, n_bins - 1))
            bvals = np.digitize(vals, bins, right=True).astype(np.float32) + 1.0
            bvals = np.clip(bvals, 1.0, float(n_bins - 1))
        else:
            bvals = np.ones_like(vals, dtype=np.float32)
        if len(cols) > max_g:
            # Keep top-expressed / deterministic random subset (sort by expression desc for deterministic zero-leakage)
            ord_idx = np.argsort(-vals)[:max_g]
            cols, bvals = cols[ord_idx], bvals[ord_idx]
        g_arr = np.empty(len(cols) + 1, dtype=np.int32)
        v_arr = np.empty(len(cols) + 1, dtype=np.float32)
        g_arr[0] = cls_id; v_arr[0] = 0.0
        g_arr[1:] = gids[cols]; v_arr[1:] = bvals
        seqs_g.append(g_arr); seqs_v.append(v_arr)
    return seqs_g, seqs_v

class ScGPTDataset(Dataset):
    def __init__(self, gs, vs, labels=None):
        self.gs = gs; self.vs = vs; self.labels = labels
    def __len__(self): return len(self.gs)
    def __getitem__(self, i):
        return self.gs[i], self.vs[i], (-1 if self.labels is None else int(self.labels[i]))

def make_collate(pad_id, pad_val):
    def collate(batch):
        gs, vs, ys = zip(*batch)
        ml = max(len(x) for x in gs)
        G = torch.full((len(gs), ml), pad_id, dtype=torch.long)
        V = torch.full((len(gs), ml), pad_val, dtype=torch.float32)
        for i, (g, v) in enumerate(zip(gs, vs)):
            l = len(g)
            G[i, :l] = torch.from_numpy(g.astype(np.int64))
            V[i, :l] = torch.from_numpy(v)
        return G, V, torch.tensor(ys, dtype=torch.long)
    return collate

def load_scgpt_model(n_cls, device):
    cfg = json.load(open(f"{SCGPT_DIR}/args.json"))
    vocab = json.load(open(f"{SCGPT_DIR}/vocab.json"))
    model = TransformerModel(
        ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"], d_hid=cfg["d_hid"],
        nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"], n_cls=n_cls, vocab=vocab,
        dropout=cfg["dropout"], pad_token=cfg["pad_token"], pad_value=cfg["pad_value"],
        do_mvc=cfg["MVC"], do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
        explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False,
    )
    sd = torch.load(f"{SCGPT_DIR}/best_model.pt", map_location="cpu", weights_only=False)
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("cls_decoder."): continue
        nk = k.replace("self_attn.Wqkv.weight", "self_attn.in_proj_weight").replace("self_attn.Wqkv.bias", "self_attn.in_proj_bias")
        new_sd[nk] = v
    model.load_state_dict(new_sd, strict=False)
    return model.to(device), vocab, cfg

@torch.no_grad()
def extract_scgpt_embs(model, gs, vs, vocab, cfg, device, batch_size=64):
    model.eval()
    pad_id = vocab[cfg["pad_token"]]
    dl = DataLoader(ScGPTDataset(gs, vs), batch_size=batch_size, shuffle=False,
                    collate_fn=make_collate(pad_id, float(cfg["pad_value"])), num_workers=2)
    embs = []
    for G, V, _ in dl:
        G, V = G.to(device), V.to(device)
        pm = G.eq(pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model._encode(G, V, src_key_padding_mask=pm)
            ce = model._get_cell_emb_from_layer(h, V)
        embs.append(ce.float().cpu().numpy())
    return np.concatenate(embs, axis=0)

def run_pair(ds_name, ref, qry, ref_ct, qry_ct, out_dir, align_upper=False, epochs=5, max_ref=60000, batch_size=32, lr=1e-4):
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda")
    if ref.n_obs > max_ref:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_ref, random_state=42)
        idx, _ = next(sss.split(np.zeros(ref.n_obs), ref.obs[ref_ct].astype(str)))
        ref = ref[idx].copy()
    y_ref_str = ref.obs[ref_ct].astype(str).to_numpy()
    y_qry_str = qry.obs[qry_ct].astype(str).to_numpy()
    classes = sorted(np.unique(y_ref_str))
    c2i = {c: i for i, c in enumerate(classes)}
    i2c = {i: c for c, i in c2i.items()}
    y_ref = np.array([c2i[c] for c in y_ref_str], dtype=np.int64)

    model, vocab, cfg = load_scgpt_model(len(classes), device)
    pad_id = vocab[cfg["pad_token"]]
    pad_val = float(cfg["pad_value"])

    t0 = time.perf_counter()
    rg, rv = tokenize_scgpt(ref, vocab, max_len=1200, align_upper=align_upper)
    t_tok_r = time.perf_counter() - t0
    t0 = time.perf_counter()
    qg, qv = tokenize_scgpt(qry, vocab, max_len=1200, align_upper=align_upper)
    t_tok_q = time.perf_counter() - t0

    rows = []

    # 1. Frozen scGPT-human + FAISS Top-50
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    Er = extract_scgpt_embs(model, rg, rv, vocab, cfg, device, batch_size=64)
    faiss.normalize_L2(Er)
    idx = faiss.IndexFlatIP(Er.shape[1]); idx.add(Er)
    t_off_zs = t_tok_r + (time.perf_counter() - t0)

    t1 = time.perf_counter()
    Eq = extract_scgpt_embs(model, qg, qv, vocab, cfg, device, batch_size=64)
    faiss.normalize_L2(Eq)
    _, I = idx.search(Eq, 50)
    yp_zs = np.array([np.unique(y_ref_str[r], return_counts=True)[0][np.argmax(np.unique(y_ref_str[r], return_counts=True)[1])] for r in I])
    t_inf_zs = t_tok_q + (time.perf_counter() - t1)
    pk_zs = torch.cuda.max_memory_allocated() / 1e6
    rec_zs = {
        "dataset": ds_name, "method": "scGPT-human (frozen retrieval)",
        "accuracy": float(accuracy_score(y_qry_str, yp_zs)),
        "macro_f1": float(f1_score(y_qry_str, yp_zs, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry_str, yp_zs, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry_str, yp_zs)),
        "train_sec": round(t_off_zs, 2), "infer_sec": round(t_inf_zs, 2), "peak_gpu_mb": round(pk_zs, 1),
    }
    print("  FROZEN:", rec_zs, flush=True); rows.append(rec_zs)
    np.save(os.path.join(out_dir, "pred_scgpt_frozen.npy"), yp_zs)

    # 2. Fine-tuned scGPT-human (strictly internal 90/10 Reference split; zero query leakage)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    # Handle ultra-rare classes with <2 cells safely
    vc = pd.Series(y_ref).value_counts()
    if (vc < 2).any():
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(y_ref))
        n_va = max(1, int(0.1 * len(y_ref)))
        va_idx, tr_idx = perm[:n_va], perm[n_va:]
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
        tr_idx, va_idx = next(sss.split(np.zeros(len(y_ref)), y_ref))

    cf = make_collate(pad_id, pad_val)
    tr_dl = DataLoader(ScGPTDataset([rg[i] for i in tr_idx], [rv[i] for i in tr_idx], y_ref[tr_idx]),
                       batch_size=batch_size, shuffle=True, collate_fn=cf, num_workers=2)
    va_dl = DataLoader(ScGPTDataset([rg[i] for i in va_idx], [rv[i] for i in va_idx], y_ref[va_idx]),
                       batch_size=64, shuffle=False, collate_fn=cf, num_workers=2)
    qr_dl = DataLoader(ScGPTDataset(qg, qv), batch_size=64, shuffle=False, collate_fn=cf, num_workers=2)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, len(tr_dl) * epochs))
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_sd = -1.0, None
    for ep in range(epochs):
        model.train()
        for G, V, Y in tr_dl:
            G, V, Y = G.to(device), V.to(device), Y.to(device)
            pm = G.eq(pad_id)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model._encode(G, V, src_key_padding_mask=pm)
                ce = model._get_cell_emb_from_layer(h, V)
                logits = model.cls_decoder(ce)
                loss = loss_fn(logits, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        model.eval()
        vp, vt = [], []
        with torch.no_grad():
            for G, V, Y in va_dl:
                G, V = G.to(device), V.to(device)
                pm = G.eq(pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model._encode(G, V, src_key_padding_mask=pm)
                    ce = model._get_cell_emb_from_layer(h, V)
                    logits = model.cls_decoder(ce)
                vp.extend(logits.argmax(dim=-1).cpu().tolist())
                vt.extend(Y.tolist())
        vf1 = f1_score(vt, vp, average="macro", zero_division=0)
        vacc = accuracy_score(vt, vp)
        print(f"    [{ds_name}] Ep {ep+1}/{epochs}: ref_val_acc={vacc:.4f}, ref_val_macroF1={vf1:.4f}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    t_tr_ft = t_tok_r + (time.perf_counter() - t0)
    model.load_state_dict(best_sd)
    model.eval()

    t1 = time.perf_counter()
    qp = []
    with torch.no_grad():
        for G, V, _ in qr_dl:
            G, V = G.to(device), V.to(device)
            pm = G.eq(pad_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model._encode(G, V, src_key_padding_mask=pm)
                ce = model._get_cell_emb_from_layer(h, V)
                logits = model.cls_decoder(ce)
            qp.extend(logits.argmax(dim=-1).cpu().tolist())
    yp_ft = np.array([i2c[i] for i in qp])
    t_inf_ft = t_tok_q + (time.perf_counter() - t1)
    pk_ft = torch.cuda.max_memory_allocated() / 1e6
    rec_ft = {
        "dataset": ds_name, "method": "scGPT-human (fine-tuned)",
        "accuracy": float(accuracy_score(y_qry_str, yp_ft)),
        "macro_f1": float(f1_score(y_qry_str, yp_ft, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry_str, yp_ft, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry_str, yp_ft)),
        "train_sec": round(t_tr_ft, 2), "infer_sec": round(t_inf_ft, 2), "peak_gpu_mb": round(pk_ft, 1),
    }
    print("  FINETUNED:", rec_ft, flush=True); rows.append(rec_ft)
    np.save(os.path.join(out_dir, "pred_scgpt_ft.npy"), yp_ft)
    del model; torch.cuda.empty_cache()
    return rows

def main():
    all_rows = []
    # 1. Arterial-Aorta
    ref_a = sc.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia/aorta_sc.h5ad"))
    qry_a = sc.read_h5ad(os.path.join(DATA_ROOT, "Arterial-Aortia/aorta_st.h5ad"))
    r_a = run_pair("Arterial-Aorta", ref_a, qry_a, "cell_type", "cell_type",
                   os.path.join(E2E_ROOT, "aorta"), epochs=5, batch_size=32)
    pd.DataFrame(r_a).to_csv(os.path.join(E2E_ROOT, "aorta/scgpt_results.csv"), index=False)
    all_rows.extend(r_a)

    # 2. Pancreas (all 4 LOPO splits)
    pan = sc.read_h5ad(os.path.join(DATA_ROOT, "Pancreas/pancreas.h5ad"))
    p_rows = []
    for tech in sorted(pan.obs["tech"].astype(str).unique()):
        rp = pan[pan.obs["tech"].astype(str) != tech].copy()
        qp = pan[pan.obs["tech"].astype(str) == tech].copy()
        p_rows.extend(run_pair(f"Pancreas ({tech})", rp, qp, "celltype", "celltype",
                               os.path.join(E2E_ROOT, f"pancreas/{tech}"), epochs=8, batch_size=32))
    pd.DataFrame(p_rows).to_csv(os.path.join(E2E_ROOT, "pancreas/scgpt_results.csv"), index=False)
    all_rows.extend(p_rows)

    # 3. PBMC-2026 (Zero-Leakage)
    ref_pb = sc.read_h5ad(os.path.join(E2E_ROOT, "pbmc2026/ref_pbmc_ding.h5ad"))
    qry_pb = sc.read_h5ad(os.path.join(E2E_ROOT, "pbmc2026/qry_pbmc_2026_v1.h5ad"))
    r_pb = run_pair("PBMC-2026 (Zero-Leakage)", ref_pb, qry_pb, "cell_type", "cell_type",
                    os.path.join(E2E_ROOT, "pbmc2026"), epochs=5, batch_size=32)
    pd.DataFrame(r_pb).to_csv(os.path.join(E2E_ROOT, "pbmc2026/scgpt_results.csv"), index=False)
    all_rows.extend(r_pb)

    # 4. Cerebellum-dev (human -> mouse, cross-species)
    ref_cb = sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev/human.h5ad"))
    qry_cb = sc.read_h5ad(os.path.join(DATA_ROOT, "Cerebellum-dev/mouse.h5ad"))
    r_cb = run_pair("Cerebellum-dev (h->m)", ref_cb, qry_cb, "cell_type", "cell_type",
                    os.path.join(E2E_ROOT, "cerebellum"), align_upper=True, epochs=5, max_ref=60000, batch_size=32)
    pd.DataFrame(r_cb).to_csv(os.path.join(E2E_ROOT, "cerebellum/scgpt_results.csv"), index=False)
    all_rows.extend(r_cb)

    pd.DataFrame(all_rows).to_csv(os.path.join(E2E_ROOT, "scgpt_all4_summary.csv"), index=False)
    print("ALL_SCGPT_END2END_DONE", flush=True)

if __name__ == "__main__":
    main()
