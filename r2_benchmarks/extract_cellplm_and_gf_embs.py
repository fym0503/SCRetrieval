#!/usr/bin/env python
import os, sys, json, time, pickle, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
AD_DATA_DIR = os.environ.get("SCRET_AD_DATA_DIR", os.path.join(DATA_ROOT, "ad_validation"))

OUT_DIR = os.environ.get("SCRET_AD_EMB_DIR", os.path.join(RESULTS_ROOT, "ad_validation", "multimodel_embs"))
GF_V1_ROOT = os.environ.get("GENEFORMER_V1_DIR", os.path.join(MODELS_ROOT, "gf_v1_12L_30M"))
D30 = os.path.join(GF_V1_ROOT, "geneformer", "gene_dictionaries_30m")
CELLPLM_REPO_DIR = os.environ.get("CELLPLM_REPO_DIR", os.path.join(MODELS_ROOT, "CellPLM"))
CELLPLM_CKPT_DIR = os.environ.get("CELLPLM_CKPT_DIR", os.path.join(CELLPLM_REPO_DIR, "ckpt"))
DATASETS = [
    ('mtg', os.path.join(AD_DATA_DIR, 'GSE220442', 'GSE220442_all6_visium.h5ad'), False),
    ('pfc', os.path.join(AD_DATA_DIR, 'GSE233208', 'GSE233208_human_pfc_visium.h5ad'), False),
    ('5xfad', os.path.join(AD_DATA_DIR, 'GSE233208', 'GSE233208_5xfad_visium.h5ad'), True),
]
os.makedirs(OUT_DIR, exist_ok=True)

with open(f'{D30}/gene_name_id_dict_gc30M.pkl', 'rb') as f:
    N2I = pickle.load(f)
N2I_UP = {k.upper(): v for k, v in N2I.items()}

def map_to_ensg_adata(adata, allowed_ensg=None):
    # Map symbol -> ENSG, keeping unique ENSG columns (first occurrence; if mouse uppercase fallback)
    vnames = adata.var_names.astype(str).tolist()
    keep_cols = []
    ensg_ids = []
    seen = set()
    for i, g in enumerate(vnames):
        eid = N2I.get(g)
        if eid is None:
            eid = N2I_UP.get(g.upper())
        if eid is not None and eid not in seen:
            if allowed_ensg is None or eid in allowed_ensg:
                seen.add(eid)
                keep_cols.append(i)
                ensg_ids.append(eid)
    sub = adata[:, keep_cols].copy()
    sub.var_names = pd.Index(ensg_ids)
    sub.obs_names_make_unique()
    return sub

def run_cellplm():
    if os.path.isdir(CELLPLM_REPO_DIR):
        sys.path.insert(0, CELLPLM_REPO_DIR)
    from CellPLM.utils import set_seed
    from CellPLM.pipeline.cell_embedding import CellEmbeddingPipeline
    set_seed(42)
    with open(os.path.join(CELLPLM_CKPT_DIR, '20231027_85M.config.json')) as f:
        cp_genes = set(json.load(f)['gene_list'])
    pipe = CellEmbeddingPipeline(
        pretrain_prefix='20231027_85M',
        pretrain_directory=CELLPLM_CKPT_DIR,
    )
    for name, path, _ in DATASETS:
        out_p = f'{OUT_DIR}/cellplm_{name}_embs.npy'
        if os.path.exists(out_p):
            print(f'[CellPLM] {name} already exists, skipping.', flush=True)
            continue
        t0 = time.time()
        print(f'[CellPLM] Loading {name} from {path}...', flush=True)
        a = ad.read_h5ad(path)
        sub = map_to_ensg_adata(a, allowed_ensg=cp_genes)
        print(f'[CellPLM] {name}: shape={sub.shape}', flush=True)
        # Process in chunks of 50,000 cells to bound RAM cleanly, batch_size=1000 matching original script
        n = sub.n_obs
        embs = np.empty((n, 512), dtype=np.float32)
        chunk = 50000
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            part = sub[s:e].copy()
            emb = pipe.predict(part, inference_config={'batch_size': 1000}, device='cuda')
            embs[s:e] = emb.cpu().numpy().astype(np.float32)
            print(f'  [CellPLM] {name} {e}/{n} ({time.time()-t0:.1f}s)', flush=True)
        assert not np.isnan(embs).any(), f'NaN in CellPLM {name}'
        np.save(out_p, embs)
        print(f'[CellPLM] Saved {out_p} shape={embs.shape} in {time.time()-t0:.1f}s', flush=True)
    del pipe
    torch.cuda.empty_cache()

def run_geneformer():
    from transformers import BertModel
    with open(f'{D30}/gene_median_dictionary_gc30M.pkl', 'rb') as f:
        med_dict = pickle.load(f)
    with open(f'{D30}/token_dictionary_gc30M.pkl', 'rb') as f:
        tok_dict = pickle.load(f)
    pad_id = tok_dict['<pad>']
    allowed = set(med_dict.keys()) & set(tok_dict.keys())
    gf = BertModel.from_pretrained(os.path.join(GF_V1_ROOT, 'gf-12L-30M-i2048')).cuda().eval()
    for name, path, _ in DATASETS:
        out_p = f'{OUT_DIR}/geneformer_{name}_embs.npy'
        if os.path.exists(out_p):
            print(f'[Geneformer] {name} already exists, skipping.', flush=True)
            continue
        t0 = time.time()
        print(f'[Geneformer] Loading {name}...', flush=True)
        a = ad.read_h5ad(path)
        sub = map_to_ensg_adata(a, allowed_ensg=allowed)
        X = sub.X.tocsr() if sp.issparse(sub.X) else sp.csr_matrix(sub.X)
        ensg = sub.var_names.astype(str).tolist()
        g_med = np.array([med_dict[g] for g in ensg], dtype=np.float32)
        g_tok = np.array([tok_dict[g] for g in ensg], dtype=np.int64)
        # Total counts across ALL genes in original adata (matching TranscriptomeTokenizer)
        tot = np.asarray(a.X.sum(axis=1)).ravel().astype(np.float32)
        n = X.shape[0]
        print(f'[Geneformer] {name}: tokenizing {n} spots ({len(ensg)} matched genes)...', flush=True)
        seqs = [None] * n
        lens = np.empty(n, dtype=np.int32)
        indptr, indices, data = X.indptr, X.indices, X.data
        for i in range(n):
            s, e = indptr[i], indptr[i+1]
            cols = indices[s:e]
            vals = data[s:e].astype(np.float32)
            pos = vals > 0
            cols, vals = cols[pos], vals[pos]
            if len(vals) == 0:
                seqs[i] = np.array([pad_id], dtype=np.int64)
                lens[i] = 1
                continue
            norm = (vals / max(tot[i], 1.0) * 10000.0) / g_med[cols]
            if len(norm) > 2048:
                top_idx = np.argpartition(-norm, 2048)[:2048]
                order = top_idx[np.argsort(-norm[top_idx], kind='mergesort')]
            else:
                order = np.argsort(-norm, kind='mergesort')
            seqs[i] = g_tok[cols[order]]
            lens[i] = len(seqs[i])
        print(f'[Geneformer] {name}: tokenized in {time.time()-t0:.1f}s (median len={int(np.median(lens))}, max={int(lens.max())})', flush=True)
        # Sort by length for minimal padding overhead
        sort_idx = np.argsort(lens)
        embs = np.empty((n, 511), dtype=np.float32)
        bs = 64
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for b in range(0, n, bs):
                idx_batch = sort_idx[b:b+bs]
                ml = int(lens[idx_batch[-1]])
                ids = torch.full((len(idx_batch), ml), pad_id, dtype=torch.long, device='cuda')
                mask = torch.zeros((len(idx_batch), ml), dtype=torch.long, device='cuda')
                for r, ci in enumerate(idx_batch):
                    sq = seqs[ci]
                    ids[r, :len(sq)] = torch.from_numpy(sq)
                    mask[r, :len(sq)] = 1
                out = gf(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                hs = out.hidden_states[-2].float()
                m = mask.unsqueeze(-1).float()
                emb = (hs * m).sum(1) / m.sum(1).clamp(min=1.0)
                embs[idx_batch] = emb[:, :511].cpu().numpy().astype(np.float32)
                if (b // bs) % 200 == 0 or b + bs >= n:
                    print(f'  [Geneformer] {name} {min(b+bs, n)}/{n} ({time.time()-t0:.1f}s)', flush=True)
        assert not np.isnan(embs).any(), f'NaN in Geneformer {name}'
        np.save(out_p, embs)
        print(f'[Geneformer] Saved {out_p} shape={embs.shape} in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if mode in ('cellplm', 'both'):
        run_cellplm()
    if mode in ('geneformer', 'both'):
        run_geneformer()
