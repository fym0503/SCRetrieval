#!/usr/bin/env python
"""
Large-Scale Multi-Organ Zero-Leakage Human Atlas Benchmark (Option A):
  Reference: Tabula Sapiens All Cells (500,000 stratified cells, ALL 180 Cell Ontology CL classes, 28 organs / 75 tissues)
  Query:     6 Independent Peer-Reviewed 2026 Human Cohorts (~60,000 cells across 6 organs:
             Lung, Small Intestine/Ileum, Adipose, Kidney, Liver, Blood-Multiome; exact CL intersection)

Strict Zero-Leakage Protocol:
  - Query labels excluded from ALL training, HVG selection (ref-only 3,000 HVGs), PCA fitting,
    and 90/10 reference-only validation checkpoint selection.
  - Macro-F1 evaluated strictly over query-present Cell Ontology classes: labels=sorted(set(y_qry)).
  - Modular CLI (--mode cpu | gpu1_fast | gpu1_scgpt_ft | gpu0_gf | merge) so all 11 workflows
    run cleanly in parallel across CPU + RTX 5090 #0 + RTX 5090 #1!
"""
import os, sys, time, json, pickle, argparse, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
import faiss

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
END2END_ROOT = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))

BASE = os.environ.get("SCRET_LARGE_ATLAS_DIR", os.path.join(END2END_ROOT, "large_atlas"))
REF_PATH = os.path.join(BASE, "ref_ts500k.h5ad")
QRY_PATH = os.path.join(BASE, "qry_6organ_2026.h5ad")
OUT_DIR = os.path.join(BASE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

SCIM_MODEL_DIR = os.environ.get("SCIMILARITY_MODEL_DIR", os.path.join(MODELS_ROOT, "scimilarity", "annotation_model_v1"))
V1_ROOT = os.environ.get("GENEFORMER_V1_DIR", os.path.join(MODELS_ROOT, "gf_v1_12L_30M"))
GF_V1_DIR = os.path.join(V1_ROOT, "gf-12L-30M-i2048")
GF_DICT_DIR = os.path.join(V1_ROOT, "geneformer", "gene_dictionaries_30m")

SCGPT_REPO_DIR = os.environ.get("SCGPT_REPO_DIR", os.path.join(MODELS_ROOT, "scGPT"))
if os.path.isdir(END2END_ROOT):
    sys.path.insert(0, END2END_ROOT)
if os.path.isdir(SCGPT_REPO_DIR):
    sys.path.insert(0, SCGPT_REPO_DIR)
sys.path.insert(0, os.path.dirname(__file__))


def gpu_cosine_top50_vote(ref_emb, qry_emb, y_ref, ref_organ=None, qry_organ=None, k=50, device="cuda"):
    """Exact float32 GPU brute-force cosine Top-K retrieval + majority vote + Top-50 retrieval metrics."""
    r = np.ascontiguousarray(ref_emb, dtype=np.float32)
    q = np.ascontiguousarray(qry_emb, dtype=np.float32)
    faiss.normalize_L2(r)
    faiss.normalize_L2(q)

    if device != "cpu" and torch.cuda.is_available():
        dev = torch.device(device)
        rt = torch.from_numpy(r).to(dev)
        I_list = []
        with torch.no_grad():
            for s in range(0, len(q), 1024):
                qt = torch.from_numpy(q[s:s + 1024]).to(dev)
                _, top_i = torch.topk(qt @ rt.T, k, dim=1, largest=True, sorted=True)
                I_list.append(top_i.cpu().numpy())
        del rt
        torch.cuda.empty_cache()
        I = np.concatenate(I_list, axis=0)
    else:
        idx = faiss.IndexFlatIP(r.shape[1])
        idx.add(r)
        _, I = idx.search(q, k)

    ret_ct = y_ref[I]
    N = len(q)
    all_lbls = np.unique(np.concatenate([y_ref, ret_ct.ravel()]))
    lbl2i = {v: i for i, v in enumerate(all_lbls)}
    r_int = np.vectorize(lbl2i.get)(ret_ct).astype(np.int32)
    counts = np.zeros((N, len(all_lbls)), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(N), k), r_int.ravel()), 1)
    y_pred = all_lbls[np.argmax(counts, axis=1)]
    return y_pred, I


def compute_retrieval_extras(I, y_ref, y_qry, k=50):
    ret_ct = y_ref[I]
    matches = (ret_ct == y_qry[:, None])
    avg_acc = float(matches.mean())
    cum_hits = np.cumsum(matches, axis=1)
    ranks = np.arange(1, k + 1, dtype=np.float64)[None, :]
    n_hits = matches.sum(axis=1)
    map_val = float(np.where(n_hits > 0, ((cum_hits / ranks) * matches).sum(axis=1) / np.maximum(n_hits, 1), 0.0).mean())
    has_hit = matches.any(axis=1)
    first_hit = np.argmax(matches, axis=1)
    mrr = float(np.where(has_hit, 1.0 / (first_hit + 1.0), 0.0).mean())
    return {"AvgAcc@50": round(avg_acc, 4), "MAP@50": round(map_val, 4), "MRR@50": round(mrr, 4)}


def evaluate_and_save(method_key, method_name, y_qry, y_pred, qry_organs, train_sec, infer_sec, peak_gpu_mb, extras=None):
    qry_classes = sorted(set(y_qry.tolist()))
    rec = {
        "dataset": "Multi-Organ (TS-500k -> 6x2026)",
        "method_key": method_key,
        "method": method_name,
        "n_qry": int(len(y_qry)),
        "n_qry_classes": int(len(qry_classes)),
        "accuracy": float(accuracy_score(y_qry, y_pred)),
        "macro_f1": float(f1_score(y_qry, y_pred, labels=qry_classes, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_qry, y_pred, labels=qry_classes, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_qry, y_pred)),
        "train_sec": round(float(train_sec), 2),
        "infer_sec": round(float(infer_sec), 2),
        "peak_gpu_mb": round(float(peak_gpu_mb), 1),
    }
    if extras:
        rec.update(extras)
    per_organ = {}
    for org in sorted(set(qry_organs.tolist())):
        m = (qry_organs == org)
        oc = sorted(set(y_qry[m].tolist()))
        per_organ[org] = {
            "n": int(m.sum()),
            "n_cls": int(len(oc)),
            "accuracy": round(float(accuracy_score(y_qry[m], y_pred[m])), 4),
            "macro_f1": round(float(f1_score(y_qry[m], y_pred[m], labels=oc, average="macro", zero_division=0)), 4),
        }
    rec["per_organ"] = per_organ
    np.save(f"{OUT_DIR}/pred_{method_key}.npy", y_pred)
    json.dump(rec, open(f"{OUT_DIR}/res_{method_key}.json", "w"), indent=2)
    print(f"  [DONE] {method_name:28s} | Acc={rec['accuracy']:.4f} | Macro-F1={rec['macro_f1']:.4f} | "
          f"BalAcc={rec['balanced_acc']:.4f} | Train={rec['train_sec']:.1f}s | Infer={rec['infer_sec']:.1f}s | "
          f"VRAM={rec['peak_gpu_mb']:.0f}MB", flush=True)
    for org, om in per_organ.items():
        print(f"      {org:18s}: Acc={om['accuracy']:.4f} F1={om['macro_f1']:.4f} (n={om['n']}, C={om['n_cls']})", flush=True)
    return rec


def load_ref_qry():
    ref = ad.read_h5ad(REF_PATH)
    qry = ad.read_h5ad(QRY_PATH)
    y_ref = ref.obs["cell_type_ontology_term_id"].astype(str).to_numpy()
    y_qry = qry.obs["cell_type_ontology_term_id"].astype(str).to_numpy()
    qry_organs = qry.obs["organ"].astype(str).to_numpy()
    return ref, qry, y_ref, y_qry, qry_organs


def get_ref_hvgs(ref, n_top=3000):
    hvg_path = f"{OUT_DIR}/ref_only_3000_hvgs.json"
    if os.path.exists(hvg_path):
        return json.load(open(hvg_path))
    tmp = ad.AnnData(X=ref.X.copy(), var=ref.var.copy())
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sc.pp.highly_variable_genes(tmp, n_top_genes=n_top, flavor="seurat")
    hvgs = tmp.var_names[tmp.var["highly_variable"]].astype(str).tolist()
    json.dump(hvgs, open(hvg_path, "w"))
    return hvgs


def run_cpu():
    """CPU workflows: PCA (FAISS Top-50) + CellTypist (default & maj. vote, official large-atlas SGD mode)."""
    import celltypist
    print("=== MODE: CPU (PCA + CellTypist) ===", flush=True)
    ref, qry, y_ref, y_qry, qry_organs = load_ref_qry()

    # 1. PCA (FAISS Top-50) strictly fitted on ref-only 3,000 HVGs
    print("\n[1/2] PCA (FAISS Top-50)...", flush=True)
    t0 = time.perf_counter()
    hvgs = get_ref_hvgs(ref, n_top=3000)
    r_sub = ad.AnnData(X=ref[:, hvgs].X.copy())
    sc.pp.normalize_total(r_sub, target_sum=1e4)
    sc.pp.log1p(r_sub)
    Xr = r_sub.X.toarray().astype(np.float32, copy=False) if sp.issparse(r_sub.X) else np.asarray(r_sub.X, dtype=np.float32)
    pca = PCA(n_components=50, svd_solver="randomized", random_state=0)
    Zr = pca.fit_transform(Xr).astype(np.float32)
    del r_sub, Xr
    faiss.normalize_L2(Zr)
    idx = faiss.IndexFlatIP(Zr.shape[1])
    idx.add(Zr)
    t_tr_pca = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_sub = ad.AnnData(X=qry[:, hvgs].X.copy())
    sc.pp.normalize_total(q_sub, target_sum=1e4)
    sc.pp.log1p(q_sub)
    Xq = q_sub.X.toarray().astype(np.float32, copy=False) if sp.issparse(q_sub.X) else np.asarray(q_sub.X, dtype=np.float32)
    Zq = pca.transform(Xq).astype(np.float32)
    del q_sub, Xq
    faiss.normalize_L2(Zq)
    _, I = idx.search(Zq, 50)
    ret_ct = y_ref[I]
    N = len(y_qry)
    all_lbls = np.unique(y_ref)
    lbl2i = {v: i for i, v in enumerate(all_lbls)}
    r_int = np.vectorize(lbl2i.get)(ret_ct).astype(np.int32)
    counts = np.zeros((N, len(all_lbls)), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(N), 50), r_int.ravel()), 1)
    yp_pca = all_lbls[np.argmax(counts, axis=1)]
    t_inf_pca = time.perf_counter() - t1
    extras_pca = compute_retrieval_extras(I, y_ref, y_qry, k=50)
    evaluate_and_save("pca_faiss", "PCA (FAISS Top-50)", y_qry, yp_pca, qry_organs, t_tr_pca, t_inf_pca, 0.0, extras_pca)

    # 2. CellTypist (official large-dataset SGD + mini_batch + feature_selection=True, per CellTypist docs for >100k atlases!)
    print("\n[2/2] CellTypist (default & maj. vote, official large-atlas use_SGD=True, mini_batch=True, feature_selection=True)...", flush=True)
    ref_ct = ad.AnnData(X=ref.X.copy(), obs=ref.obs[["cell_type_ontology_term_id"]].copy(), var=ref.var.copy())
    qry_ct = ad.AnnData(X=qry.X.copy(), obs=qry.obs[["cell_type_ontology_term_id"]].copy(), var=qry.var.copy())
    ref_ct.var_names = ref_ct.var["feature_name"].astype(str)
    qry_ct.var_names = qry_ct.var["feature_name"].astype(str)
    ref_ct.var_names_make_unique()
    qry_ct.var_names_make_unique()
    sc.pp.normalize_total(ref_ct, target_sum=1e4)
    sc.pp.log1p(ref_ct)
    sc.pp.normalize_total(qry_ct, target_sum=1e4)
    sc.pp.log1p(qry_ct)

    t0 = time.perf_counter()
    ct_model = celltypist.train(
        ref_ct, labels="cell_type_ontology_term_id",
        n_jobs=16, use_SGD=True, mini_batch=True,
        feature_selection=True, top_genes=300, max_iter=100,
    )
    t_tr_ct = time.perf_counter() - t0
    ct_model.write(f"{OUT_DIR}/celltypist_ts500k.pkl")

    t1 = time.perf_counter()
    pred_def = celltypist.annotate(qry_ct, model=ct_model, majority_voting=False)
    yp_def = pred_def.predicted_labels["predicted_labels"].astype(str).to_numpy()
    t_inf_def = time.perf_counter() - t1
    evaluate_and_save("celltypist_default", "CellTypist (default)", y_qry, yp_def, qry_organs, t_tr_ct, t_inf_def, 0.0)

    t2 = time.perf_counter()
    pred_mv = celltypist.annotate(qry_ct, model=ct_model, majority_voting=True)
    yp_mv = pred_mv.predicted_labels["majority_voting"].astype(str).to_numpy()
    t_inf_mv = time.perf_counter() - t2
    evaluate_and_save("celltypist_mv", "CellTypist (maj. vote)", y_qry, yp_mv, qry_organs, t_tr_ct, t_inf_mv, 0.0)


def run_gpu1_fast():
    """GPU 1 fast suite: SCimilarity (frozen), scGPT-human (frozen), scVI (FAISS), scANVI (zs) & scANVI+scArches."""
    import scvi
    from scimilarity import CellEmbedding, align_dataset
    from scimilarity.utils import lognorm_counts
    _parent_r2 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _parent_r2 not in sys.path:
        sys.path.insert(0, _parent_r2)
    from run_scgpt_official_collator_all4 import prep_dataset, embed_official, load_scgpt_model

    device = torch.device("cuda")
    print("=== MODE: GPU1_FAST (SCimilarity + scGPT frozen + scVI + scANVI/scArches) ===", flush=True)
    ref, qry, y_ref, y_qry, qry_organs = load_ref_qry()

    # 1. SCimilarity (frozen)
    if not os.path.exists(f"{OUT_DIR}/res_scimilarity_frozen.json"):
        print("\n[1/4] SCimilarity (frozen)...", flush=True)
        ce = CellEmbedding(SCIM_MODEL_DIR, use_gpu=True)

        def embed_scim_chunked(a, bs=25000):
            embs = np.empty((a.n_obs, 128), dtype=np.float32)
            for s in range(0, a.n_obs, bs):
                e = min(a.n_obs, s + bs)
                sub = ad.AnnData(X=a.X[s:e].copy(), var=a.var.copy())
                sub.var_names = sub.var["feature_name"].astype(str)
                sub.var_names_make_unique()
                sub = align_dataset(sub, ce.gene_order, gene_overlap_threshold=50)
                sub.layers["counts"] = sub.X
                sub = lognorm_counts(sub)
                embs[s:e] = ce.get_embeddings(sub.X)
            return embs

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        Er = embed_scim_chunked(ref)
        t_off = time.perf_counter() - t0
        t1 = time.perf_counter()
        Eq = embed_scim_chunked(qry)
        yp, I = gpu_cosine_top50_vote(Er, Eq, y_ref, k=50, device="cuda")
        t_inf = time.perf_counter() - t1
        pk = torch.cuda.max_memory_allocated() / 1e6
        evaluate_and_save("scimilarity_frozen", "SCimilarity (frozen)", y_qry, yp, qry_organs, t_off, t_inf, pk,
                          compute_retrieval_extras(I, y_ref, y_qry, k=50))
        del ce, Er, Eq
        torch.cuda.empty_cache()
    else:
        print("\n[1/4] SCimilarity (frozen) already done — skipping.", flush=True)

    # 2. scGPT-human (frozen, official DataCollator)
    if not os.path.exists(f"{OUT_DIR}/res_scgpt_frozen.json"):
        print("\n[2/4] scGPT-human (frozen)...", flush=True)
        torch.cuda.reset_peak_memory_stats()
        scgpt_mod, scgpt_vocab, scgpt_cfg = load_scgpt_model(1, device)
        t0 = time.perf_counter()
        ds_r, nr = prep_dataset(ref, scgpt_vocab, scgpt_cfg, align_upper=False)
        print(f"  scGPT ref mapped genes: {nr}", flush=True)
        Er = embed_official(scgpt_mod, ds_r, scgpt_vocab, scgpt_cfg, device, batch_size=128)
        t_off = time.perf_counter() - t0
        t1 = time.perf_counter()
        ds_q, _ = prep_dataset(qry, scgpt_vocab, scgpt_cfg, align_upper=False)
        Eq = embed_official(scgpt_mod, ds_q, scgpt_vocab, scgpt_cfg, device, batch_size=128)
        yp, I = gpu_cosine_top50_vote(Er, Eq, y_ref, k=50, device="cuda")
        t_inf = time.perf_counter() - t1
        pk = torch.cuda.max_memory_allocated() / 1e6
        evaluate_and_save("scgpt_frozen", "scGPT-human (frozen)", y_qry, yp, qry_organs, t_off, t_inf, pk,
                          compute_retrieval_extras(I, y_ref, y_qry, k=50))
        del scgpt_mod, ds_r, ds_q, Er, Eq
        torch.cuda.empty_cache()
    else:
        print("\n[2/4] scGPT-human (frozen) already done — skipping.", flush=True)

    # 3 & 4. Canonical scVI (FAISS Top-50) + scANVI (zero-shot) + scANVI + scArches
    print("\n[3-4/4] Canonical scVI + scANVI (zero-shot) + scANVI + scArches...", flush=True)
    hvgs = get_ref_hvgs(ref, n_top=3000)
    ref_s = ad.AnnData(X=ref[:, hvgs].X.copy(), obs=ref.obs[["batch", "cell_type_ontology_term_id"]].copy(), var=ref[:, hvgs].var.copy())
    qry_s = ad.AnnData(X=qry[:, hvgs].X.copy(), obs=qry.obs[["study", "cell_type_ontology_term_id"]].copy(), var=qry[:, hvgs].var.copy())
    ref_s.layers["counts"] = ref_s.X.copy()
    qry_s.layers["counts"] = qry_s.X.copy()
    ref_s.obs["_batch"] = ref_s.obs["batch"].astype(str)
    qry_s.obs["_batch"] = qry_s.obs["study"].astype(str)  # each unseen 2026 study is an unseen batch!
    ref_s.obs["_label"] = ref_s.obs["cell_type_ontology_term_id"].astype(str)
    qry_s.obs["_label"] = "Unknown"

    scvi.settings.seed = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    scvi.model.SCVI.setup_anndata(ref_s, layer="counts", batch_key="_batch", labels_key="_label")
    vae = scvi.model.SCVI(
        ref_s, n_layers=2, n_latent=30, gene_likelihood="nb",
        encode_covariates=True, deeply_inject_covariates=False,
        use_layer_norm="both", use_batch_norm="none",
    )
    vae.train(max_epochs=40, early_stopping=True, batch_size=512, accelerator="gpu", devices=1)
    Z_ref_scvi = vae.get_latent_representation(ref_s)
    t_tr_scvi = time.perf_counter() - t0

    # scVI FAISS Top-50 (zero-shot query projection through trained scVI encoder)
    t1 = time.perf_counter()
    scvi.model.SCVI.prepare_query_anndata(qry_s, vae)
    q_scvi = scvi.model.SCVI.load_query_data(qry_s, vae)
    q_scvi.is_trained_ = True
    Z_qry_scvi = q_scvi.get_latent_representation(qry_s)
    yp_scvi, I_scvi = gpu_cosine_top50_vote(Z_ref_scvi, Z_qry_scvi, y_ref, k=50, device="cuda")
    t_inf_scvi = time.perf_counter() - t1
    pk_scvi = torch.cuda.max_memory_allocated() / 1e6
    evaluate_and_save("scvi_faiss", "scVI (FAISS Top-50)", y_qry, yp_scvi, qry_organs, t_tr_scvi, t_inf_scvi, pk_scvi,
                      compute_retrieval_extras(I_scvi, y_ref, y_qry, k=50))
    del q_scvi, Z_ref_scvi, Z_qry_scvi

    # scANVI training from scVI
    t_sa0 = time.perf_counter()
    scanvi = scvi.model.SCANVI.from_scvi_model(vae, labels_key="_label", unlabeled_category="Unknown")
    scanvi.train(max_epochs=15, early_stopping=True, batch_size=512, accelerator="gpu", devices=1)
    t_tr_scanvi = t_tr_scvi + (time.perf_counter() - t_sa0)

    # scANVI (zero-shot)
    t2 = time.perf_counter()
    scvi.model.SCANVI.prepare_query_anndata(qry_s, scanvi)
    q_zs = scvi.model.SCANVI.load_query_data(qry_s, scanvi)
    q_zs.is_trained_ = True
    yp_zs = np.asarray(q_zs.predict(qry_s), dtype=str)
    t_inf_zs = time.perf_counter() - t2
    pk_zs = torch.cuda.max_memory_allocated() / 1e6
    evaluate_and_save("scanvi_zs", "scANVI (zero-shot)", y_qry, yp_zs, qry_organs, t_tr_scanvi, t_inf_zs, pk_zs)
    del q_zs

    # Canonical scANVI + scArches unsupervised query surgery (ZERO query labels!)
    t3 = time.perf_counter()
    q_arch = scvi.model.SCANVI.load_query_data(qry_s, scanvi)
    q_arch.train(max_epochs=25, batch_size=512, plan_kwargs={"weight_decay": 0.0}, accelerator="gpu", devices=1)
    yp_arch = np.asarray(q_arch.predict(qry_s), dtype=str)
    t_inf_arch = time.perf_counter() - t3
    pk_arch = torch.cuda.max_memory_allocated() / 1e6
    evaluate_and_save("scanvi_scarches", "scANVI + scArches", y_qry, yp_arch, qry_organs, t_tr_scanvi, t_inf_arch, pk_arch)
    del vae, scanvi, q_arch
    torch.cuda.empty_cache()


def run_gpu1_scgpt_ft(epochs=3, batch_size=64, lr=1e-4):
    """GPU 1: Task-specific Fine-tuned scGPT-human on FULL 500k ref x 180 classes (official DataCollator)."""
    from scgpt.data_collator import DataCollator
    _parent_r2 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if _parent_r2 not in sys.path:
        sys.path.insert(0, _parent_r2)
    from run_scgpt_official_collator_all4 import prep_dataset, load_scgpt_model

    device = torch.device("cuda")
    print(f"=== MODE: GPU1_SCGPT_FT (FULL 500k x 180 classes, {epochs} epochs) ===", flush=True)
    ref, qry, y_ref_str, y_qry_str, qry_organs = load_ref_qry()
    classes = sorted(set(y_ref_str.tolist()))
    c2i = {c: i for i, c in enumerate(classes)}
    i2c = np.array(classes)
    y_ref = np.array([c2i[c] for c in y_ref_str], dtype=np.int64)

    torch.manual_seed(42)
    np.random.seed(42)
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
    ds_ref, _ = prep_dataset(ref, vocab, cfg, align_upper=False, labels=y_ref)
    vc = pd.Series(y_ref).value_counts()
    if (vc < 2).any():
        perm = np.random.default_rng(42).permutation(len(y_ref))
        n_v = int(0.1 * len(y_ref))
        val_idx, tr_idx = perm[:n_v], perm[n_v:]
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
        tr_idx, val_idx = next(sss.split(np.zeros(len(y_ref)), y_ref))

    tr_dl = DataLoader(torch.utils.data.Subset(ds_ref, tr_idx), batch_size=batch_size, shuffle=True,
                       collate_fn=col_with_y, num_workers=4, pin_memory=True)
    va_dl = DataLoader(torch.utils.data.Subset(ds_ref, val_idx), batch_size=batch_size * 2, shuffle=False,
                       collate_fn=col_with_y, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=len(tr_dl) * epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_f1, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        ep_t = time.perf_counter()
        model.train()
        for b in tr_dl:
            G = b["gene"].to(device, non_blocking=True)
            V = b["expr"].to(device, non_blocking=True)
            Y = b["label"].to(device, non_blocking=True)
            pm = G.eq(pad_id)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model._encode(G, V, src_key_padding_mask=pm)
                logits = model.cls_decoder(h[:, 0, :])
                loss = loss_fn(logits, Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        vp = []
        with torch.no_grad():
            for b in va_dl:
                G = b["gene"].to(device, non_blocking=True)
                V = b["expr"].to(device, non_blocking=True)
                pm = G.eq(pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model._encode(G, V, src_key_padding_mask=pm)
                    logits = model.cls_decoder(h[:, 0, :])
                vp.append(logits.argmax(dim=-1).cpu().numpy())
        vp = np.concatenate(vp)
        va_acc = float(accuracy_score(y_ref[val_idx], vp))
        va_f1 = float(f1_score(y_ref[val_idx], vp, average="macro", zero_division=0))
        print(f"  [scGPT FT] ep {ep}/{epochs}: ref_val_acc={va_acc:.4f} ref_val_f1={va_f1:.4f} ({time.perf_counter()-ep_t:.1f}s)", flush=True)
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t_train = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    t1 = time.perf_counter()
    ds_qry, _ = prep_dataset(qry, vocab, cfg, align_upper=False)
    qr_dl = DataLoader(ds_qry, batch_size=batch_size * 2, shuffle=False, collate_fn=col_with_y, num_workers=4, pin_memory=True)
    qp = []
    with torch.no_grad():
        for b in qr_dl:
            G = b["gene"].to(device, non_blocking=True)
            V = b["expr"].to(device, non_blocking=True)
            pm = G.eq(pad_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model._encode(G, V, src_key_padding_mask=pm)
                logits = model.cls_decoder(h[:, 0, :])
            qp.append(logits.argmax(dim=-1).cpu().numpy())
    yp = i2c[np.concatenate(qp)]
    t_inf = time.perf_counter() - t1
    pk = torch.cuda.max_memory_allocated() / 1e6
    evaluate_and_save("scgpt_ft", "scGPT-human (FT)", y_qry_str, yp, qry_organs, t_train, t_inf, pk)


def run_gpu0_gf_v1(epochs=3, batch_size=64, lr=5e-5):
    """GPU 0: Exact Manuscript Geneformer-12L-30M (V1) Frozen + Full-500k Fine-tuned."""
    from run_gf_v1_all4_and_ablation import (
        TOKEN_DICT_PATH, GENE_NAME_ID_PATH, MEDIAN_DICT_PATH,
        tokenize_adata_v1, extract_v1_frozen, run_v1_finetune,
    )
    print(f"=== MODE: GPU0_GF_V1 (Geneformer-12L-30M Frozen + FULL 500k FT, {epochs} epochs) ===", flush=True)
    token_dict = pickle.load(open(TOKEN_DICT_PATH, "rb"))
    gene_name_id = pickle.load(open(GENE_NAME_ID_PATH, "rb"))
    median_dict = pickle.load(open(MEDIAN_DICT_PATH, "rb"))
    pad_id = int(token_dict["<pad>"])

    ref, qry, y_ref, y_qry, qry_organs = load_ref_qry()
    t0 = time.perf_counter()
    ref_seqs, n_rg = tokenize_adata_v1(ref, token_dict, gene_name_id, median_dict, max_len=2048)
    t_tok_r = time.perf_counter() - t0
    t1 = time.perf_counter()
    qry_seqs, n_qg = tokenize_adata_v1(qry, token_dict, gene_name_id, median_dict, max_len=2048)
    t_tok_q = time.perf_counter() - t1
    print(f"  Tokenized V1: ref={len(ref_seqs)} ({n_rg}g, {t_tok_r:.1f}s) | qry={len(qry_seqs)} ({n_qg}g, {t_tok_q:.1f}s)", flush=True)
    del ref, qry

    # 1. Frozen V1
    print("\n[1/2] Geneformer-12L-30M (frozen)...", flush=True)
    torch.cuda.reset_peak_memory_stats()
    tf0 = time.perf_counter()
    Er = extract_v1_frozen(ref_seqs, pad_id, batch_size=128)
    t_off = t_tok_r + (time.perf_counter() - tf0)
    tf1 = time.perf_counter()
    Eq = extract_v1_frozen(qry_seqs, pad_id, batch_size=128)
    yp, I = gpu_cosine_top50_vote(Er, Eq, y_ref, k=50, device="cuda")
    t_inf = t_tok_q + (time.perf_counter() - tf1)
    pk = torch.cuda.max_memory_allocated() / 1e6
    evaluate_and_save("gf_v1_frozen", "Geneformer-12L-30M (frozen)", y_qry, yp, qry_organs, t_off, t_inf, pk,
                      compute_retrieval_extras(I, y_ref, y_qry, k=50))
    del Er, Eq
    torch.cuda.empty_cache()

    # 2. Full-500k Fine-tuned V1
    print(f"\n[2/2] Geneformer-12L-30M (FT, FULL 500k x 180 classes, {epochs} epochs)...", flush=True)
    m_ft, yp_ft, t_tr, t_in, pk_ft, _ = run_v1_finetune(
        ref_seqs, y_ref, qry_seqs, y_qry, pad_id, lr=lr, epochs=epochs, batch_size=batch_size
    )
    evaluate_and_save("gf_v1_ft", "Geneformer-12L-30M (FT)", y_qry, yp_ft, qry_organs, t_tok_r + t_tr, t_tok_q + t_in, pk_ft)


def merge_results():
    import glob
    rows = []
    for p in sorted(glob.glob(f"{OUT_DIR}/res_*.json")):
        d = json.load(open(p))
        r = {k: v for k, v in d.items() if k != "per_organ"}
        for org, om in d.get("per_organ", {}).items():
            r[f"{org}_acc"] = om["accuracy"]
            r[f"{org}_f1"] = om["macro_f1"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/large_atlas_all11_summary.csv", index=False)
    print(df[["method", "accuracy", "macro_f1", "balanced_acc", "train_sec", "infer_sec", "peak_gpu_mb"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["cpu", "gpu1_fast", "gpu1_scgpt_ft", "gpu0_gf", "merge"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()
    if args.mode == "cpu":
        run_cpu()
    elif args.mode == "gpu1_fast":
        run_gpu1_fast()
    elif args.mode == "gpu1_scgpt_ft":
        run_gpu1_scgpt_ft(epochs=args.epochs, batch_size=args.batch_size)
    elif args.mode == "gpu0_gf":
        run_gpu0_gf_v1(epochs=args.epochs, batch_size=args.batch_size)
    elif args.mode == "merge":
        merge_results()
