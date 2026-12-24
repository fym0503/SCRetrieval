#!/usr/bin/env python
"""
GPU 0 Phase-2 Root-Cause Fix Pipeline:
  Stage 1: MERFISH 295-Gene Control v2 (exact Manuscript MAP@50, disjoint Yang split,
           symbol-aligned 291g shared panel, official DataCollator scGPT, official CLS
           Geneformer-V2, Balanced_Acc + Macro_F1, and ADHC1 micron-scale spatial export!)
  Stage 2: Canonical scANVI + scArches across all 4 Major 1 datasets (proper batch_key,
           encode_covariates=True, deeply_inject_covariates=False, use_layer_norm="both",
           use_batch_norm="none", exact labels=sorted(set(y_qry)) Macro-F1!)
"""
import os, sys, json, time, pickle, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import faiss, torch, scvi
from torch.utils.data import DataLoader
from transformers import BertModel
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from scimilarity import CellEmbedding, align_dataset
from scimilarity.utils import lognorm_counts

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
AD_DATA_DIR = os.environ.get("SCRET_AD_DATA_DIR", os.path.join(DATA_ROOT, "ad_validation"))
sys.path.insert(0, os.path.join(REPO_ROOT, "quantitative_metrics"))
from metrics import evaluate_ranked_results
sys.path.insert(0, os.path.dirname(__file__))
from run_scgpt_official_collator_all4 import prep_dataset, embed_official, load_scgpt_model
def extract_official_scgpt(adata, model, vocab, cfg, device, align_upper=False):
    ds, _ = prep_dataset(adata, vocab, cfg, align_upper=align_upper)
    return embed_official(model, ds, vocab, cfg, device, batch_size=96)
from run_geneformer_ft import TOKEN_DICT_PATH, GENE_NAME_ID_PATH, MEDIAN_DICT_PATH, PRETRAINED_DIR, tokenize_adata, CellTokenDataset, collate_fn

DEVICE = torch.device("cuda")

# =============================================================================
# STAGE 1: MERFISH 295-Gene Control v2 (Exact MAP@50 + 291g + ADHC1 spatial)
# =============================================================================
BASE_M = os.environ.get("SCRET_MERFISH_DIR", os.path.join(DATA_ROOT, "merfish_control"))
OUT_M = os.path.join(BASE_M, "results_v2")
os.makedirs(OUT_M, exist_ok=True)
MODEL_DIR = os.environ.get("SCIMILARITY_MODEL_DIR", os.path.join(MODELS_ROOT, "scimilarity", "annotation_model_v1"))
REF_EMB_PATH = os.environ.get("SCRET_AD_REF_EMB", os.path.join(AD_DATA_DIR, "scimilarity_ref_embeds.npy"))
REF_OBS_PATH = os.environ.get("SCRET_AD_REF_OBS", os.path.join(AD_DATA_DIR, "combined_reference_obs.csv.gz"))
SHARED_7 = {"Neuron", "Oligodendrocyte", "Astrocyte", "Microglia", "Endothelial", "OPC", "Pericyte"}

def embed_scim(adata, ce, gene_col=None, batch_size=15000):
    n = adata.n_obs
    embs = np.empty((n, 128), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        sub = adata[s:e].copy()
        if gene_col is not None and gene_col in sub.var.columns:
            sub.var_names = sub.var[gene_col].astype(str)
        sub.var_names_make_unique()
        sub = align_dataset(sub, ce.gene_order, gene_overlap_threshold=50)
        sub.layers["counts"] = sub.X
        sub = lognorm_counts(sub)
        embs[s:e] = ce.get_embeddings(sub.X)
    return embs

@torch.no_grad()
def extract_gf_cls(seqs, batch_size=64):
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

def eval_retrieval_exact_map(ref_emb, qry_emb, ref_ct, qry_ct, ref_ba=None, k=50, return_votes=False):
    r = np.ascontiguousarray(ref_emb, dtype=np.float32)
    q = np.ascontiguousarray(qry_emb, dtype=np.float32)
    faiss.normalize_L2(r); faiss.normalize_L2(q)
    # Exact brute-force cosine Top-K on RTX 5090 (~0.2s for 1M x 35k!)
    rt = torch.from_numpy(r).to(DEVICE, dtype=torch.float16)
    I_list = []
    bs = 2048
    with torch.no_grad():
        for s_i in range(0, len(q), bs):
            qt = torch.from_numpy(q[s_i:s_i+bs]).to(DEVICE, dtype=torch.float16)
            sims = qt @ rt.T
            _, top_i = torch.topk(sims, k, dim=1, largest=True, sorted=True)
            I_list.append(top_i.cpu().numpy())
    del rt; torch.cuda.empty_cache()
    I = np.concatenate(I_list, axis=0)
    ret_ct = ref_ct[I]
    matches = (ret_ct == qry_ct[:, None])
    N = len(qry_ct)
    all_lbls = np.unique(np.concatenate([qry_ct, ret_ct.ravel()]))
    lbl2i = {v: i for i, v in enumerate(all_lbls)}
    q_int = np.array([lbl2i[v] for v in qry_ct], dtype=np.int32)
    r_int = np.vectorize(lbl2i.get)(ret_ct).astype(np.int32)
    counts = np.zeros((N, len(all_lbls)), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(N), k), r_int.ravel()), 1)
    vote_idx = np.argmax(counts, axis=1)
    votes = all_lbls[vote_idx]
    vote_acc = float((votes == qry_ct).mean())
    avg_acc = float(matches.mean())
    # Exact Manuscript MAP@k
    cum_hits = np.cumsum(matches, axis=1)
    ranks = np.arange(1, k + 1, dtype=np.float64)[None, :]
    n_hits = matches.sum(axis=1)
    map_val = float(np.where(n_hits > 0, ((cum_hits / ranks) * matches).sum(axis=1) / np.maximum(n_hits, 1), 0.0).mean())
    has_hit = matches.any(axis=1)
    first_hit = np.argmax(matches, axis=1)
    mrr = float(np.where(has_hit, 1.0 / (first_hit + 1.0), 0.0).mean())
    if ref_ba is None: ref_ba = np.full(len(ref_ct), "B0")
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

def run_merfish_v2():
    print("\n================ STAGE 1: MERFISH v2 (EXACT MAP@50 + 291g + ADHC1 SPATIAL) ================", flush=True)
    merf = sc.read_h5ad(os.path.join(BASE_M, "ADHC1_MERFISH.h5ad"))
    sc_inh = sc.read_h5ad(f"{BASE_M}/sc_inhouse_25k.h5ad")
    y_ad = sc.read_h5ad(f"{BASE_M}/Yang_2022_Nature_AD.h5ad")
    y_no = sc.read_h5ad(f"{BASE_M}/Yang_2022_Nature_NO.h5ad")
    yang = ad.concat([y_ad, y_no], join="outer")
    yang = yang[yang.obs["celltype"].astype(str).isin(SHARED_7)].copy()

    ens2sym = dict(zip(sc_inh.var_names.astype(str), sc_inh.var["feature_name"].astype(str)))
    ens2sym.update(dict(zip(merf.var["ensembl_id"].astype(str), merf.var["feature_name"].astype(str))))
    gf_dict = pickle.load(open(GENE_NAME_ID_PATH, "rb"))
    for sym, eid in gf_dict.items():
        if eid not in ens2sym: ens2sym[eid] = sym
    yang.var["ensembl_id"] = yang.var_names.astype(str)
    yang.var["feature_name"] = [ens2sym.get(e, e) for e in yang.var_names.astype(str)]

    # Symbol-aligned views for clean 291-gene intersection (retains MAPT, GABBR1, etc.)
    def sym_indexed(a):
        b = a.copy()
        b.var_names = b.var["feature_name"].astype(str)
        b.var_names_make_unique()
        return b

    merf_s = sym_indexed(merf)
    inh_s = sym_indexed(sc_inh)
    yang_s = sym_indexed(yang)
    shared_sym_291 = yang_s.var_names.intersection(inh_s.var_names).intersection(merf_s.var_names)
    shared_sym_full = yang_s.var_names.intersection(inh_s.var_names)
    print(f"MERFISH={merf.n_vars} | Symbol shared_panel={len(shared_sym_291)} | Full shared={len(shared_sym_full)}", flush=True)

    # Disjoint stratified Yang splits (25k LOSO query vs 40k Part B ref!)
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
    yang_q = yang[sorted(idx_q)].copy()
    yang_ref = yang[sorted(idx_r)].copy()
    yang_ref_s = sym_indexed(yang_ref)
    yang_q_s = sym_indexed(yang_q)

    sc_inh_panel = inh_s[:, shared_sym_291].copy()
    yang_q_panel = yang_q_s[:, shared_sym_291].copy()
    merf_panel = merf_s[:, shared_sym_291].copy()

    q_inh_ct = sc_inh.obs["celltype"].astype(str).to_numpy()
    q_merf_ct = merf.obs["celltype"].astype(str).to_numpy()
    yref_ct = yang_ref.obs["celltype"].astype(str).to_numpy()
    yref_ba = yang_ref.obs["orig.ident"].astype(str).to_numpy()
    yq_ct = yang_q.obs["celltype"].astype(str).to_numpy()

    rows = []
    # Part A: SCimilarity vs 1M Focused AD Atlas & LOSO 895k
    ce = CellEmbedding(MODEL_DIR, use_gpu=True)
    ref_obs = pd.read_csv(REF_OBS_PATH)
    ref_emb = np.load(REF_EMB_PATH).astype(np.float32)
    ref_ct = ref_obs["celltype"].astype(str).to_numpy()
    ref_st = ref_obs["Study"].astype(str).to_numpy()

    e_inh_full = embed_scim(sc_inh, ce, gene_col="feature_name")
    e_inh_pan = embed_scim(sc_inh_panel, ce)
    e_merf = embed_scim(merf, ce, gene_col="feature_name")
    e_yq_full = embed_scim(yang_q, ce, gene_col="feature_name")
    e_yq_pan = embed_scim(yang_q_panel, ce)

    for label, emb, ct, save_sp in [
        ("sc_inhouse_Full", e_inh_full, q_inh_ct, False),
        (f"sc_inhouse_panel_{len(shared_sym_291)}g", e_inh_pan, q_inh_ct, False),
        ("ADHC1_MERFISH_295g", e_merf, q_merf_ct, True),
    ]:
        if save_sp:
            r, pred_scim_1m = eval_retrieval_exact_map(ref_emb, emb, ref_ct, ct, ref_st, k=50, return_votes=True)
        else:
            r = eval_retrieval_exact_map(ref_emb, emb, ref_ct, ct, ref_st, k=50)
        r.update({"setting": "Full_1M_AD_Atlas", "model": "SCimilarity", "query_condition": label})
        print(f"  [1M SCim] {label}: Comp={r['Acc_Composite']} MAP={r['MAP@50']} BalAcc={r['Balanced_Acc']} F1={r['Macro_F1']}", flush=True)
        rows.append(r)

    mask_ny = (ref_st != "Yang_2022_Nature")
    ref_emb_ny = np.ascontiguousarray(ref_emb[mask_ny])
    for label, emb, ct in [
        ("Yang2022_Public_Full", e_yq_full, yq_ct),
        (f"Yang2022_Public_panel_{len(shared_sym_291)}g", e_yq_pan, yq_ct),
        ("ADHC1_MERFISH_295g", e_merf, q_merf_ct),
    ]:
        r = eval_retrieval_exact_map(ref_emb_ny, emb, ref_ct[mask_ny], ct, ref_st[mask_ny], k=50)
        r.update({"setting": "LOSO_895k_Atlas", "model": "SCimilarity", "query_condition": label})
        print(f"  [LOSO SCim] {label}: Comp={r['Acc_Composite']} MAP={r['MAP@50']} BalAcc={r['Balanced_Acc']}", flush=True)
        rows.append(r)
    del ref_emb, ref_emb_ny

    # Part B1: SCimilarity vs Yang 40k
    e_yref = embed_scim(yang_ref, ce, gene_col="feature_name")
    for label, emb, ct, save_sp in [
        ("sc_inhouse_Full", e_inh_full, q_inh_ct, False),
        (f"sc_inhouse_panel_{len(shared_sym_291)}g", e_inh_pan, q_inh_ct, False),
        ("ADHC1_MERFISH_295g", e_merf, q_merf_ct, True),
    ]:
        if save_sp:
            r, pred_scim_40k = eval_retrieval_exact_map(e_yref, emb, yref_ct, ct, yref_ba, k=50, return_votes=True)
        else:
            r = eval_retrieval_exact_map(e_yref, emb, yref_ct, ct, yref_ba, k=50)
        r.update({"setting": "Public_Yang40k_Ref", "model": "SCimilarity", "query_condition": label})
        print(f"  [40k SCim] {label}: Comp={r['Acc_Composite']} BalAcc={r['Balanced_Acc']}", flush=True)
        rows.append(r)
    del ce; torch.cuda.empty_cache()

    # Part B2: Official DataCollator scGPT-human vs Yang 40k
    scgpt_mod, scgpt_vocab, scgpt_cfg = load_scgpt_model(1, DEVICE)
    e_yr_sg = extract_official_scgpt(yang_ref_s, scgpt_mod, scgpt_vocab, scgpt_cfg, DEVICE)
    e_if_sg = extract_official_scgpt(inh_s, scgpt_mod, scgpt_vocab, scgpt_cfg, DEVICE)
    e_ip_sg = extract_official_scgpt(sc_inh_panel, scgpt_mod, scgpt_vocab, scgpt_cfg, DEVICE)
    e_mf_sg = extract_official_scgpt(merf_panel, scgpt_mod, scgpt_vocab, scgpt_cfg, DEVICE)
    for label, emb, ct in [
        ("sc_inhouse_Full", e_if_sg, q_inh_ct),
        (f"sc_inhouse_panel_{len(shared_sym_291)}g", e_ip_sg, q_inh_ct),
        ("ADHC1_MERFISH_295g", e_mf_sg, q_merf_ct),
    ]:
        r = eval_retrieval_exact_map(e_yr_sg, emb, yref_ct, ct, yref_ba, k=50)
        r.update({"setting": "Public_Yang40k_Ref", "model": "scGPT-human", "query_condition": label})
        print(f"  [40k scGPT-official] {label}: Comp={r['Acc_Composite']} BalAcc={r['Balanced_Acc']}", flush=True)
        rows.append(r)
    del scgpt_mod; torch.cuda.empty_cache()

    # Part B3: Official CLS Geneformer-V2-104M vs Yang 40k
    td = pickle.load(open(TOKEN_DICT_PATH, "rb"))
    gni = pickle.load(open(GENE_NAME_ID_PATH, "rb"))
    md = pickle.load(open(MEDIAN_DICT_PATH, "rb"))
    e_yr_gf = extract_gf_cls(tokenize_adata(yang_ref_s, td, gni, md, max_len=1024))
    e_if_gf = extract_gf_cls(tokenize_adata(inh_s, td, gni, md, max_len=1024))
    e_ip_gf = extract_gf_cls(tokenize_adata(sc_inh_panel, td, gni, md, max_len=1024))
    e_mf_gf = extract_gf_cls(tokenize_adata(merf_panel, td, gni, md, max_len=1024))
    for label, emb, ct in [
        ("sc_inhouse_Full", e_if_gf, q_inh_ct),
        (f"sc_inhouse_panel_{len(shared_sym_291)}g", e_ip_gf, q_inh_ct),
        ("ADHC1_MERFISH_295g", e_mf_gf, q_merf_ct),
    ]:
        r = eval_retrieval_exact_map(e_yr_gf, emb, yref_ct, ct, yref_ba, k=50)
        r.update({"setting": "Public_Yang40k_Ref", "model": "Geneformer-V2-104M", "query_condition": label})
        print(f"  [40k GF-V2-cls] {label}: Comp={r['Acc_Composite']} BalAcc={r['Balanced_Acc']}", flush=True)
        rows.append(r)

    # Part B4: Shared-panel PCA, scVI, LDVAE (symbol-aligned 291g!)
    pred_pca_291 = None
    def run_tm(panel_tag, genes, q_list):
        nonlocal pred_pca_291
        yr = yang_ref_s[:, genes].copy()
        yr_n = yr.copy(); sc.pp.normalize_total(yr_n, target_sum=1e4); sc.pp.log1p(yr_n)
        if len(genes) > 3000:
            sc.pp.highly_variable_genes(yr_n, n_top_genes=3000, flavor="seurat")
            use_g = yr_n.var_names[yr_n.var["highly_variable"]]
        else:
            use_g = genes
        Xr = yr_n[:, use_g].X
        if sp.issparse(Xr): Xr = Xr.toarray()
        pca = PCA(n_components=50, random_state=0)
        Zr_p = pca.fit_transform(np.asarray(Xr, dtype=np.float32))
        for qname, qa, qct in q_list:
            qa_n = qa[:, use_g].copy(); sc.pp.normalize_total(qa_n, target_sum=1e4); sc.pp.log1p(qa_n)
            Xq = qa_n.X
            if sp.issparse(Xq): Xq = Xq.toarray()
            Zq_p = pca.transform(np.asarray(Xq, dtype=np.float32))
            if qname.startswith("ADHC1"):
                r, pred_pca_291 = eval_retrieval_exact_map(Zr_p, Zq_p, yref_ct, qct, yref_ba, k=50, return_votes=True)
            else:
                r = eval_retrieval_exact_map(Zr_p, Zq_p, yref_ct, qct, yref_ba, k=50)
            r.update({"setting": "Public_Yang40k_Ref", "model": "PCA", "query_condition": qname})
            print(f"  [40k PCA {panel_tag}] {qname}: Comp={r['Acc_Composite']} BalAcc={r['Balanced_Acc']}", flush=True)
            rows.append(r)

        scvi.settings.seed = 0
        yr_c = yr[:, use_g].copy(); yr_c.layers["counts"] = yr_c.X.copy()
        scvi.model.SCVI.setup_anndata(yr_c, layer="counts")
        vae = scvi.model.SCVI(yr_c, n_layers=2, n_latent=30, gene_likelihood="nb")
        vae.train(max_epochs=80, early_stopping=True, accelerator="gpu", devices=1)
        Zr_v = vae.get_latent_representation(yr_c)
        for qname, qa, qct in q_list:
            qa_c = qa[:, use_g].copy(); qa_c.layers["counts"] = qa_c.X.copy()
            Zq_v = vae.get_latent_representation(qa_c)
            r = eval_retrieval_exact_map(Zr_v, Zq_v, yref_ct, qct, yref_ba, k=50)
            r.update({"setting": "Public_Yang40k_Ref", "model": "scVI", "query_condition": qname})
            print(f"  [40k scVI {panel_tag}] {qname}: Comp={r['Acc_Composite']} BalAcc={r['Balanced_Acc']}", flush=True)
            rows.append(r)

        scvi.model.LinearSCVI.setup_anndata(yr_c, layer="counts")
        lvae = scvi.model.LinearSCVI(yr_c, n_latent=30)
        lvae.train(max_epochs=80, early_stopping=True, accelerator="gpu", devices=1)
        Zr_l = lvae.get_latent_representation(yr_c)
        for qname, qa, qct in q_list:
            qa_c = qa[:, use_g].copy(); qa_c.layers["counts"] = qa_c.X.copy()
            Zq_l = lvae.get_latent_representation(qa_c)
            r = eval_retrieval_exact_map(Zr_l, Zq_l, yref_ct, qct, yref_ba, k=50)
            r.update({"setting": "Public_Yang40k_Ref", "model": "LDVAE", "query_condition": qname})
            print(f"  [40k LDVAE {panel_tag}] {qname}: Comp={r['Acc_Composite']} BalAcc={r['Balanced_Acc']}", flush=True)
            rows.append(r)

    run_tm("Full", shared_sym_full, [("sc_inhouse_Full", inh_s, q_inh_ct)])
    run_tm(f"{len(shared_sym_291)}g", shared_sym_291, [
        (f"sc_inhouse_panel_{len(shared_sym_291)}g", inh_s, q_inh_ct),
        ("ADHC1_MERFISH_295g", merf_s, q_merf_ct),
    ])

    pd.DataFrame(rows).to_csv(f"{OUT_M}/merfish_295_control_results_v2.csv", index=False)
    with open(f"{OUT_M}/merfish_295_control_results_v2.json", "w") as f:
        json.dump(rows, f, indent=2)

    # Export ADHC1 micron-scale spatial map CSV for Phase-2 Response Figure R4!
    sp_df = pd.DataFrame({
        "center_x": merf.obs["center_x"].to_numpy(dtype=np.float32),
        "center_y": merf.obs["center_y"].to_numpy(dtype=np.float32),
        "gt_celltype": q_merf_ct,
        "pred_scim_1m": pred_scim_1m,
        "pred_scim_40k": pred_scim_40k,
        "pred_pca_shared": pred_pca_291,
    })
    sp_df.to_csv(f"{OUT_M}/ADHC1_spatial_predictions.csv.gz", index=False)
    print(f"Saved ADHC1 spatial predictions: {sp_df.shape}", flush=True)


# =============================================================================
# STAGE 2: Canonical scANVI + scArches across ALL 4 Major 1 datasets!
# =============================================================================
def get_counts_int(a):
    a = a.copy()
    x = a.X[:min(50, a.n_obs)]
    if hasattr(x, "toarray"): x = x.toarray()
    if not np.allclose(x, np.round(x)) and a.raw is not None and a.var_names.isin(a.raw.var_names).all():
        a.X = a.raw[:, a.var_names].X.copy()
    if sp.issparse(a.X):
        a.X = sp.csr_matrix(np.rint(a.X.toarray() if a.X.nnz == 0 else a.X.data).astype(np.float32)) if False else a.X.copy()
        a.X.data = np.rint(np.clip(a.X.data, 0, None)).astype(np.float32)
    else:
        a.X = np.rint(np.clip(a.X, 0, None)).astype(np.float32)
    return a

def make_rec_8cls(ds, method, y_true, y_pred, t_train, t_inf, peak_mb):
    lbls = sorted(set(y_true))
    return {
        "dataset": ds, "method": method,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=lbls, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=lbls, average="weighted", zero_division=0)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "train_sec": round(t_train, 2), "infer_sec": round(t_inf, 2), "peak_gpu_mb": round(peak_mb, 1),
    }

def run_canonical_scanvi_pair(ds_name, ref, qry, ref_ct, qry_ct, ref_batch_col, out_dir, align_upper=False):
    os.makedirs(out_dir, exist_ok=True)
    ref = get_counts_int(ref); qry = get_counts_int(qry)
    if "feature_name" in ref.var.columns: ref.var_names = ref.var["feature_name"].astype(str)
    if "feature_name" in qry.var.columns: qry.var_names = qry.var["feature_name"].astype(str)
    if align_upper:
        ref.var_names = ref.var_names.str.upper()
        qry.var_names = qry.var_names.str.upper()
    ref.var_names_make_unique(); qry.var_names_make_unique()
    common = ref.var_names.intersection(qry.var_names)
    ref = ref[:, common].copy(); qry = qry[:, common].copy()

    # Zero-leakage HVG selection strictly on Reference
    ref_n = ref.copy(); sc.pp.normalize_total(ref_n, target_sum=1e4); sc.pp.log1p(ref_n)
    n_hvg = min(3000, ref_n.n_vars)
    sc.pp.highly_variable_genes(ref_n, n_top_genes=n_hvg, flavor="seurat")
    hvgs = ref_n.var_names[ref_n.var["highly_variable"]].tolist()

    ref_s = ref[:, hvgs].copy(); qry_s = qry[:, hvgs].copy()
    ref_s.layers["counts"] = ref_s.X.copy(); qry_s.layers["counts"] = qry_s.X.copy()
    ref_s.obs["_batch"] = ref_s.obs[ref_batch_col].astype(str) if ref_batch_col in ref_s.obs.columns else "ref_batch"
    qry_s.obs["_batch"] = "query_unseen_batch"
    ref_s.obs["_label"] = ref_s.obs[ref_ct].astype(str)
    qry_s.obs["_label"] = "Unknown"
    y_qry = qry_s.obs[qry_ct].astype(str).to_numpy()

    scvi.settings.seed = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    scvi.model.SCVI.setup_anndata(ref_s, layer="counts", batch_key="_batch", labels_key="_label")
    # Mandatory canonical scArches surgery architecture flags!
    vae = scvi.model.SCVI(
        ref_s, n_layers=2, n_latent=30, gene_likelihood="nb",
        encode_covariates=True, deeply_inject_covariates=False,
        use_layer_norm="both", use_batch_norm="none",
    )
    max_ep_scvi = 80 if ref_s.n_obs < 80000 else 50
    max_ep_scanvi = 25 if ref_s.n_obs < 80000 else 15
    vae.train(max_epochs=max_ep_scvi, early_stopping=True, accelerator="gpu", devices=1)
    scanvi = scvi.model.SCANVI.from_scvi_model(vae, labels_key="_label", unlabeled_category="Unknown")
    scanvi.train(max_epochs=max_ep_scanvi, early_stopping=True, accelerator="gpu", devices=1)
    t_train = time.perf_counter() - t0

    # (a) Zero-shot scANVI prediction (no query training!)
    t1 = time.perf_counter()
    scvi.model.SCANVI.prepare_query_anndata(qry_s, scanvi)
    q_zs = scvi.model.SCANVI.load_query_data(qry_s, scanvi)
    yp_zs = np.asarray(q_zs.predict(qry_s), dtype=str)
    t_inf_zs = time.perf_counter() - t1
    pk_zs = torch.cuda.max_memory_allocated() / 1e6
    rec_zs = make_rec_8cls(ds_name, "scANVI (zero-shot)", y_qry, yp_zs, t_train, t_inf_zs, pk_zs)
    np.save(f"{out_dir}/pred_scanvi_zs_canon.npy", yp_zs)
    print(f"  [scANVI zs canon] {ds_name}: Acc={rec_zs['accuracy']:.4f} F1={rec_zs['macro_f1']:.4f} t={t_train:.1f}s/{t_inf_zs:.1f}s n_batch_ref={scanvi.module.n_batch} n_batch_q={q_zs.module.n_batch}", flush=True)

    # (b) Canonical scANVI + scArches unsupervised query surgery (NO query labels!)
    t2 = time.perf_counter()
    q_arch = scvi.model.SCANVI.load_query_data(qry_s, scanvi)
    q_arch.train(max_epochs=30, plan_kwargs={"weight_decay": 0.0}, accelerator="gpu", devices=1)
    yp_arch = np.asarray(q_arch.predict(qry_s), dtype=str)
    t_inf_arch = time.perf_counter() - t2
    pk_arch = torch.cuda.max_memory_allocated() / 1e6
    rec_arch = make_rec_8cls(ds_name, "scANVI + scArches", y_qry, yp_arch, t_train, t_inf_arch, pk_arch)
    np.save(f"{out_dir}/pred_scanvi_scarches_canon.npy", yp_arch)
    print(f"  [scANVI+scArches canon] {ds_name}: Acc={rec_arch['accuracy']:.4f} F1={rec_arch['macro_f1']:.4f} t={t_train:.1f}s/{t_inf_arch:.1f}s", flush=True)
    del vae, scanvi, q_zs, q_arch; torch.cuda.empty_cache()
    return [rec_zs, rec_arch]

def run_all_canonical_scanvi():
    print("\n================ STAGE 2: CANONICAL scANVI + scArches (ALL 4 DATASETS) ================", flush=True)
    E2E = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
    D = DATA_ROOT
    rows = []

    # 1. Pancreas (all 4 LOPO splits)
    pan = sc.read_h5ad(f"{D}/Pancreas/pancreas.h5ad")
    for tech in sorted(pan.obs["tech"].astype(str).unique()):
        ref = pan[pan.obs["tech"].astype(str) != tech].copy()
        qry = pan[pan.obs["tech"].astype(str) == tech].copy()
        rows.extend(run_canonical_scanvi_pair(f"Pancreas_{tech}", ref, qry, "celltype", "celltype", "tech", f"{E2E}/pancreas/split_{tech}"))

    # 2. PBMC-2026
    p_ref = sc.read_h5ad(f"{E2E}/pbmc2026/ref_pbmc_ding.h5ad")
    p_qry = sc.read_h5ad(f"{E2E}/pbmc2026/qry_pbmc_2026_v1.h5ad")
    rows.extend(run_canonical_scanvi_pair("PBMC_2026", p_ref, p_qry, "cell_type", "cell_type", "Method", f"{E2E}/pbmc2026"))

    # 3. Cerebellum-dev (full 179,173 ref -> 115,190 mouse qry)
    c_ref = sc.read_h5ad(f"{D}/Cerebellum-dev/human.h5ad")
    c_qry = sc.read_h5ad(f"{D}/Cerebellum-dev/mouse.h5ad")
    rows.extend(run_canonical_scanvi_pair("Cerebellum_dev", c_ref, c_qry, "cell_type", "cell_type", "batch", f"{E2E}/cerebellum", align_upper=True))

    # 4. Arterial-Aorta
    a_ref = sc.read_h5ad(f"{D}/Arterial-Aortia/aorta_sc.h5ad")
    a_qry = sc.read_h5ad(f"{D}/Arterial-Aortia/aorta_st.h5ad")
    rows.extend(run_canonical_scanvi_pair("Arterial_Aorta", a_ref, a_qry, "cell_type", "cell_type", "donor_id", f"{E2E}/aorta"))

    out = f"{E2E}/scanvi_scarches_canonical_all4.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out, "\nALL_GPU0_DONE", flush=True)

if __name__ == "__main__":
    run_merfish_v2()
    run_all_canonical_scanvi()
