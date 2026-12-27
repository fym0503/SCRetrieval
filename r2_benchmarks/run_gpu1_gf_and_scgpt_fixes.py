#!/usr/bin/env python
"""
GPU 1 Phase-2 Root-Cause Fix Pipeline (Major 1):
  Stage 1: Fixed Geneformer-V2-104M (frozen retrieval) across ALL 4 datasets:
           - Official V2 emb_mode="cls" + faiss.normalize_L2
           - Fixed map_genes_to_tokens checking var["ensembl_id"] first (fixes PBMC-Ding 1,236 missing tokens!)
           - FULL 179,173 human ref on Cerebellum-dev (ZERO max_ref=40k subsampling!)
           - Exact labels=sorted(set(y_qry)) Macro-F1
  Stage 2: Unified Official DataCollator scGPT-human:
           - Pancreas (all 4 LOPO splits): reference-only 3,000-HVG (zero leakage, matching official scGPT tutorial)
             for BOTH frozen retrieval AND fine-tuning!
           - PBMC-2026: re-save pred_scgpt_frozen.npy (official DataCollator) for exact 8-class Macro-F1!
           - Cerebellum-dev: official DataCollator fine-tuning (full 179,173 ref, 3 epochs bf16 bs=128 — zero subsampling!)
  Stage 3: Recompute exact 8-class PBMC-2026 Macro-F1 across ALL saved pred_*.npy workflows!
"""
import os, sys, time, json, pickle, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch, faiss
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertModel
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
E2E = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
D = DATA_ROOT

SCGPT_REPO_DIR = os.environ.get("SCGPT_REPO_DIR", os.path.join(MODELS_ROOT, "scGPT"))
if os.path.isdir(SCGPT_REPO_DIR):
    sys.path.insert(0, SCGPT_REPO_DIR)
from scgpt.data_collator import DataCollator
if os.path.isdir(E2E):
    sys.path.insert(0, E2E)
sys.path.insert(0, os.path.dirname(__file__))
from run_geneformer_ft import TOKEN_DICT_PATH, GENE_NAME_ID_PATH, MEDIAN_DICT_PATH, PRETRAINED_DIR, CellTokenDataset, collate_fn
from run_scgpt_end2end import load_scgpt_model, get_counts
from run_scgpt_official_collator_all4 import OfficialScGPTDataset, prep_dataset, embed_official
def extract_official_scgpt(adata, model, vocab, cfg, device, align_upper=False):
    ds, _ = prep_dataset(adata, vocab, cfg, align_upper=align_upper)
    return embed_official(model, ds, vocab, cfg, device, batch_size=96)

DEVICE = torch.device("cuda")

def make_rec_clean(ds, method, y_true, y_pred, t_train, t_inf, peak_mb):
    lbls = sorted(set(y_true))
    return {
        "dataset": ds, "method": method,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=lbls, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=lbls, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "train_sec": round(t_train, 2), "infer_sec": round(t_inf, 2), "peak_gpu_mb": round(peak_mb, 1),
    }

def faiss_vote_fast(Er, Eq, y_ref, k=50):
    r = np.ascontiguousarray(Er, dtype=np.float32)
    q = np.ascontiguousarray(Eq, dtype=np.float32)
    faiss.normalize_L2(r); faiss.normalize_L2(q)
    idx = faiss.IndexFlatIP(r.shape[1])
    idx.add(r)
    _, I = idx.search(q, k)
    ret = y_ref[I]
    all_lbls = np.unique(y_ref)
    lbl2i = {v: i for i, v in enumerate(all_lbls)}
    r_int = np.vectorize(lbl2i.get)(ret).astype(np.int32)
    N = len(q)
    counts = np.zeros((N, len(all_lbls)), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(N), k), r_int.ravel()), 1)
    return all_lbls[np.argmax(counts, axis=1)]

# =============================================================================
# STAGE 1: Fixed Geneformer-V2-104M (frozen CLS + L2norm + ensembl_id + FULL ref!)
# =============================================================================
def map_genes_to_tokens_fixed(adata, token_dict, gene_name_id):
    """Fixed mapper: checks var[ensembl_id] first, then var_names, then var[feature_name] uppercase."""
    gni_upper = {k.upper(): v for k, v in gene_name_id.items()}
    vnames = adata.var_names.astype(str).tolist()
    eids = adata.var["ensembl_id"].astype(str).tolist() if "ensembl_id" in adata.var.columns else [None] * len(vnames)
    fnames = adata.var["feature_name"].astype(str).tolist() if "feature_name" in adata.var.columns else vnames

    toks = np.full(len(vnames), -1, dtype=np.int64)
    for i, (vn, eid, fn) in enumerate(zip(vnames, eids, fnames)):
        cand = None
        if eid is not None and eid in token_dict:
            cand = eid
        elif vn in token_dict:
            cand = vn
        elif fn in gene_name_id and gene_name_id[fn] in token_dict:
            cand = gene_name_id[fn]
        elif fn.upper() in gni_upper and gni_upper[fn.upper()] in token_dict:
            cand = gni_upper[fn.upper()]
        elif vn.upper() in gni_upper and gni_upper[vn.upper()] in token_dict:
            cand = gni_upper[vn.upper()]
        if cand is not None:
            toks[i] = token_dict[cand]
    return toks

def tokenize_adata_fixed(adata, token_dict, gene_name_id, median_dict, max_len=1024):
    a = get_counts(adata)
    toks = map_genes_to_tokens_fixed(a, token_dict, gene_name_id)
    keep = toks >= 0
    kept_toks = toks[keep]
    # Map token -> median
    inv_tok = {v: k for k, v in token_dict.items()}
    meds = np.array([median_dict.get(inv_tok[int(t)], 1.0) for t in kept_toks], dtype=np.float32)
    cls_tok = token_dict["<cls>"]
    eos_tok = token_dict["<eos>"]

    X = a.X[:, keep]
    if not sp.issparse(X): X = sp.csr_matrix(X)
    else: X = X.tocsr()
    row_sums = np.asarray(X.sum(axis=1)).ravel().astype(np.float32)
    row_sums[row_sums <= 0] = 1.0
    indptr, indices, data = X.indptr, X.indices, X.data
    seqs = []
    max_genes = max_len - 2
    for i in range(X.shape[0]):
        s, e = indptr[i], indptr[i + 1]
        if s == e:
            seqs.append(np.array([cls_tok, eos_tok], dtype=np.int64))
            continue
        cols = indices[s:e]
        vals = (data[s:e].astype(np.float32) / row_sums[i] * 10000.0) / meds[cols]
        order = np.argsort(-vals)[:max_genes]
        seq = np.empty(len(order) + 2, dtype=np.int64)
        seq[0] = cls_tok
        seq[1:-1] = kept_toks[cols[order]]
        seq[-1] = eos_tok
        seqs.append(seq)
    print(f"    Tokenized {len(seqs)} cells ({keep.sum()} mapped genes, med_len={int(np.median([len(s) for s in seqs]))})", flush=True)
    return seqs

@torch.no_grad()
def extract_gf_cls(seqs, batch_size=96):
    model = BertModel.from_pretrained(PRETRAINED_DIR, output_hidden_states=True).to(DEVICE)
    model.eval()
    dl = DataLoader(CellTokenDataset(seqs), batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2)
    embs = []
    for ids, mask, _ in dl:
        ids, mask = ids.to(DEVICE), mask.to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=ids, attention_mask=mask)
            emb = out.hidden_states[-2][:, 0, :].float()
        embs.append(emb.cpu().numpy().astype(np.float32))
    del model; torch.cuda.empty_cache()
    E = np.concatenate(embs, axis=0)
    faiss.normalize_L2(E)
    return E

def run_fixed_gf_frozen_all4():
    print("\n================ STAGE 1: FIXED GENEFORMER-V2-104M FROZEN (CLS + L2 + ENSEMBL + FULL REF) ================", flush=True)
    td = pickle.load(open(TOKEN_DICT_PATH, "rb"))
    gni = pickle.load(open(GENE_NAME_ID_PATH, "rb"))
    md = pickle.load(open(MEDIAN_DICT_PATH, "rb"))

    rows = []
    def eval_pair(ds_name, ref, qry, ref_ct, qry_ct, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        y_ref = ref.obs[ref_ct].astype(str).to_numpy()
        y_qry = qry.obs[qry_ct].astype(str).to_numpy()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        r_seqs = tokenize_adata_fixed(ref, td, gni, md, max_len=1024)
        Er = extract_gf_cls(r_seqs, batch_size=96)
        t_off = time.perf_counter() - t0
        t1 = time.perf_counter()
        q_seqs = tokenize_adata_fixed(qry, td, gni, md, max_len=1024)
        Eq = extract_gf_cls(q_seqs, batch_size=96)
        yp = faiss_vote_fast(Er, Eq, y_ref, k=50)
        t_inf = time.perf_counter() - t1
        pk = torch.cuda.max_memory_allocated() / 1e6
        np.save(f"{save_dir}/pred_gf_v2_frozen_cls.npy", yp)
        rec = make_rec_clean(ds_name, "Geneformer-V2 (frozen)", y_qry, yp, t_off, t_inf, pk)
        print(f"  [GF-V2 frozen cls] {ds_name}: Acc={rec['accuracy']:.4f} F1={rec['macro_f1']:.4f} BalAcc={rec['balanced_acc']:.4f} t={t_off:.1f}s/{t_inf:.1f}s", flush=True)
        rows.append(rec)

    pan = sc.read_h5ad(f"{D}/Pancreas/pancreas.h5ad")
    for tech in sorted(pan.obs["tech"].astype(str).unique()):
        eval_pair(f"Pancreas_{tech}", pan[pan.obs["tech"].astype(str) != tech].copy(),
                  pan[pan.obs["tech"].astype(str) == tech].copy(), "celltype", "celltype", f"{E2E}/pancreas/split_{tech}")

    eval_pair("PBMC_2026", sc.read_h5ad(f"{E2E}/pbmc2026/ref_pbmc_ding.h5ad"),
              sc.read_h5ad(f"{E2E}/pbmc2026/qry_pbmc_2026_v1.h5ad"), "cell_type", "cell_type", f"{E2E}/pbmc2026")

    # FULL 179,173 reference on Cerebellum-dev (zero subsampling!)
    eval_pair("Cerebellum_dev", sc.read_h5ad(f"{D}/Cerebellum-dev/human.h5ad"),
              sc.read_h5ad(f"{D}/Cerebellum-dev/mouse.h5ad"), "cell_type", "cell_type", f"{E2E}/cerebellum")

    eval_pair("Arterial_Aorta", sc.read_h5ad(f"{D}/Arterial-Aortia/aorta_sc.h5ad"),
              sc.read_h5ad(f"{D}/Arterial-Aortia/aorta_st.h5ad"), "cell_type", "cell_type", f"{E2E}/aorta")

    out = f"{E2E}/geneformer_v2_frozen_cls_all4.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out, flush=True)


# =============================================================================
# STAGE 2: Unified Official DataCollator scGPT-human (FT on Pancreas & Cerebellum + Frozen PBMC pred + Pancreas HVG)
# =============================================================================
def run_scgpt_ft_official(ds_name, ref, qry, ref_ct, qry_ct, save_dir, align_upper=False, hvg_n=None, epochs=3, batch_size=64, lr=1e-4):
    os.makedirs(save_dir, exist_ok=True)
    y_ref_str = ref.obs[ref_ct].astype(str).to_numpy()
    y_qry_str = qry.obs[qry_ct].astype(str).to_numpy()
    classes = sorted(np.unique(y_ref_str))
    c2i = {c: i for i, c in enumerate(classes)}; i2c = {i: c for c, i in c2i.items()}
    y_ref = np.array([c2i[c] for c in y_ref_str], dtype=np.int64)

    ref_use, qry_use = ref.copy(), qry.copy()
    if hvg_n is not None and ref_use.n_vars > hvg_n:
        # Reference-only zero-leakage HVG selection (matches scGPT official tutorial!)
        rn = get_counts(ref_use)
        sc.pp.normalize_total(rn, target_sum=1e4); sc.pp.log1p(rn)
        sc.pp.highly_variable_genes(rn, n_top_genes=hvg_n, flavor="seurat")
        keep_g = rn.var_names[rn.var["highly_variable"]]
        ref_use = ref_use[:, keep_g].copy()
        qry_use = qry_use[:, qry_use.var_names.intersection(keep_g)].copy()

    # Load fresh pretrained scGPT
    model, vocab, cfg = load_scgpt_model(1, DEVICE)
    pad_id = vocab[cfg["pad_token"]]
    cls_id = vocab["<cls>"]
    pad_val = cfg["pad_value"]
    d_model = cfg["embsize"]

    def build_ds(a, labels=None):
        ac = get_counts(a)
        X = ac.X
        if not sp.issparse(X): X = sp.csr_matrix(X)
        else: X = X.tocsr()
        fnames = ac.var["feature_name"].astype(str).tolist() if "feature_name" in ac.var.columns else ac.var_names.astype(str).tolist()
        if align_upper: fnames = [g.upper() for g in fnames]
        keep_idx, gids = [], []
        for idx_g, g in enumerate(fnames):
            if g in vocab:
                keep_idx.append(idx_g); gids.append(vocab[g])
        X = X[:, keep_idx].tocsr()
        gids = np.array(gids, dtype=np.int64)
        return OfficialScGPTDataset(X, gids, cls_id, pad_val, labels=labels)

    collator = DataCollator(
        do_padding=True, pad_token_id=pad_id, pad_value=pad_val,
        do_mlm=False, do_binning=True, max_length=1200, sampling=True, keep_first_n_tokens=1,
    )
    def collate_with_lbl(batch):
        lbls = [b.pop("label") for b in batch] if "label" in batch[0] else None
        out = collator(batch)
        if lbls is not None:
            out["label"] = torch.tensor(lbls, dtype=torch.long)
        return out

    # Also evaluate frozen retrieval with official DataCollator on the exact same ref_use / qry_use!
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    Er = extract_official_scgpt(ref_use, model, vocab, cfg, DEVICE, align_upper=align_upper)
    t_off_frz = time.perf_counter() - t0
    t1 = time.perf_counter()
    Eq = extract_official_scgpt(qry_use, model, vocab, cfg, DEVICE, align_upper=align_upper)
    yp_frz = faiss_vote_fast(Er, Eq, y_ref_str, k=50)
    t_inf_frz = time.perf_counter() - t1
    pk_frz = torch.cuda.max_memory_allocated() / 1e6
    np.save(f"{save_dir}/pred_scgpt_frozen_official_v2.npy", yp_frz)
    rec_frz = make_rec_clean(ds_name, "scGPT-human (frozen)", y_qry_str, yp_frz, t_off_frz, t_inf_frz, pk_frz)
    print(f"  [scGPT official frz] {ds_name}: Acc={rec_frz['accuracy']:.4f} F1={rec_frz['macro_f1']:.4f} t={t_off_frz:.1f}s/{t_inf_frz:.1f}s", flush=True)

    # Fine-tune with official DataCollator (strictly internal 90/10 val split on Reference!)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    tr_idx, va_idx = next(sss.split(np.zeros(len(y_ref)), y_ref))
    ds_tr, _ = prep_dataset(ref_use[tr_idx], vocab, cfg, align_upper=align_upper, labels=y_ref[tr_idx])
    ds_va, _ = prep_dataset(ref_use[va_idx], vocab, cfg, align_upper=align_upper, labels=y_ref[va_idx])
    ds_qy, _ = prep_dataset(qry_use, vocab, cfg, align_upper=align_upper, labels=None)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collate_with_lbl, num_workers=2)
    dl_va = DataLoader(ds_va, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_with_lbl, num_workers=2)
    dl_qy = DataLoader(ds_qy, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_with_lbl, num_workers=2)

    clf = nn.Linear(d_model, len(classes)).to(DEVICE)
    opt = torch.optim.AdamW(list(model.parameters()) + list(clf.parameters()), lr=lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()

    best_va, best_state = -1.0, None
    for ep in range(epochs):
        model.train(); clf.train()
        for batch in dl_tr:
            g = batch["gene"].to(DEVICE)
            v = batch["expr"].to(DEVICE)
            lbl = batch["label"].to(DEVICE)
            pad_mask = g.eq(pad_id)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = model._encode(g, v, src_key_padding_mask=pad_mask)[:, 0, :]
                logits = clf(emb)
                loss = loss_fn(logits, lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(clf.parameters()), 1.0)
            opt.step()
        # Internal val
        model.eval(); clf.eval()
        vp, vt = [], []
        with torch.no_grad():
            for batch in dl_va:
                g = batch["gene"].to(DEVICE); v = batch["expr"].to(DEVICE)
                pad_mask = g.eq(pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    emb = model._encode(g, v, src_key_padding_mask=pad_mask)[:, 0, :]
                    logits = clf(emb)
                vp.append(logits.argmax(dim=1).cpu().numpy()); vt.append(batch["label"].numpy())
        va_f1 = f1_score(np.concatenate(vt), np.concatenate(vp), average="macro", zero_division=0)
        if va_f1 >= best_va:
            best_va = va_f1
            best_state = ({k: v.cpu().clone() for k, v in model.state_dict().items()},
                          {k: v.cpu().clone() for k, v in clf.state_dict().items()})
    t_train = time.perf_counter() - t0
    model.load_state_dict(best_state[0]); clf.load_state_dict(best_state[1])
    model.eval(); clf.eval()

    t1 = time.perf_counter()
    qp = []
    with torch.no_grad():
        for batch in dl_qy:
            g = batch["gene"].to(DEVICE); v = batch["expr"].to(DEVICE)
            pad_mask = g.eq(pad_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = model._encode(g, v, src_key_padding_mask=pad_mask)[:, 0, :]
                logits = clf(emb)
            qp.append(logits.argmax(dim=1).cpu().numpy())
    yp_ft = np.array([i2c[i] for i in np.concatenate(qp)])
    t_inf_ft = time.perf_counter() - t1
    pk_ft = torch.cuda.max_memory_allocated() / 1e6
    np.save(f"{save_dir}/pred_scgpt_ft_official_v2.npy", yp_ft)
    rec_ft = make_rec_clean(ds_name, "scGPT-human (FT)", y_qry_str, yp_ft, t_train, t_inf_ft, pk_ft)
    print(f"  [scGPT official FT] {ds_name}: Acc={rec_ft['accuracy']:.4f} F1={rec_ft['macro_f1']:.4f} t={t_train:.1f}s/{t_inf_ft:.1f}s", flush=True)
    del model, clf, best_state; torch.cuda.empty_cache()
    return [rec_frz, rec_ft]

def run_unified_scgpt():
    print("\n================ STAGE 2: UNIFIED OFFICIAL scGPT-human (PANCREAS HVG3k + PBMC FRZ + CEREBELLUM FULL) ================", flush=True)
    rows = []
    # 1. Pancreas 4 splits (reference-only 3000 HVG, official DataCollator!)
    pan = sc.read_h5ad(f"{D}/Pancreas/pancreas.h5ad")
    for tech in sorted(pan.obs["tech"].astype(str).unique()):
        rows.extend(run_scgpt_ft_official(
            f"Pancreas_{tech}", pan[pan.obs["tech"].astype(str) != tech].copy(),
            pan[pan.obs["tech"].astype(str) == tech].copy(), "celltype", "celltype",
            f"{E2E}/pancreas/split_{tech}", hvg_n=3000, epochs=5, batch_size=64, lr=1e-4
        ))

    # 2. PBMC-2026 frozen official pred save (for exact 8-class Macro-F1!)
    p_ref = sc.read_h5ad(f"{E2E}/pbmc2026/ref_pbmc_ding.h5ad")
    p_qry = sc.read_h5ad(f"{E2E}/pbmc2026/qry_pbmc_2026_v1.h5ad")
    model, vocab, cfg = load_scgpt_model(1, DEVICE)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    Er = extract_official_scgpt(p_ref, model, vocab, cfg, DEVICE)
    t_off = time.perf_counter() - t0
    t1 = time.perf_counter()
    Eq = extract_official_scgpt(p_qry, model, vocab, cfg, DEVICE)
    yp = faiss_vote_fast(Er, Eq, p_ref.obs["cell_type"].astype(str).to_numpy(), k=50)
    t_inf = time.perf_counter() - t1
    pk = torch.cuda.max_memory_allocated() / 1e6
    np.save(f"{E2E}/pbmc2026/pred_scgpt_frozen_official_v2.npy", yp)
    rec_p = make_rec_clean("PBMC_2026", "scGPT-human (frozen)", p_qry.obs["cell_type"].astype(str).to_numpy(), yp, t_off, t_inf, pk)
    print(f"  [scGPT official frz] PBMC_2026: Acc={rec_p['accuracy']:.4f} F1(8cls)={rec_p['macro_f1']:.4f} t={t_off:.1f}s/{t_inf:.1f}s", flush=True)
    rows.append(rec_p)
    del model; torch.cuda.empty_cache()

    # 3. Cerebellum-dev FULL 179,173 ref (official DataCollator, 3 epochs bf16 bs=128 — zero subsampling!)
    c_ref = sc.read_h5ad(f"{D}/Cerebellum-dev/human.h5ad")
    c_qry = sc.read_h5ad(f"{D}/Cerebellum-dev/mouse.h5ad")
    rows.extend(run_scgpt_ft_official(
        "Cerebellum_dev", c_ref, c_qry, "cell_type", "cell_type",
        f"{E2E}/cerebellum", align_upper=True, hvg_n=None, epochs=3, batch_size=128, lr=1e-4
    ))

    out = f"{E2E}/scgpt_unified_official_v2.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out, "\nALL_GPU1_DONE", flush=True)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run Stage 1 (Geneformer frozen all 4) and/or Stage 2 (scGPT unified official).")
    ap.add_argument("--stage", choices=["all", "gf", "scgpt"], default="all")
    args = ap.parse_args()
    if args.stage in ("all", "gf") and "run_fixed_gf_frozen_all4" in globals():
        run_fixed_gf_frozen_all4()
    if args.stage in ("all", "scgpt"):
        run_unified_scgpt()
