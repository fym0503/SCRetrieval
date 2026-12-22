#!/usr/bin/env python
import os, sys, json, time, warnings
warnings.filterwarnings('ignore')
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
AD_DATA_DIR = os.environ.get("SCRET_AD_DATA_DIR", os.path.join(DATA_ROOT, "ad_validation"))
SCGPT_REPO_DIR = os.environ.get("SCGPT_REPO_DIR", os.path.join(MODELS_ROOT, "scGPT"))
if os.path.isdir(SCGPT_REPO_DIR):
    sys.path.insert(0, SCGPT_REPO_DIR)

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset, DataLoader, SequentialSampler
from scgpt.tokenizer import GeneVocab
from scgpt.model import TransformerModel
from scgpt.data_collator import DataCollator
from scgpt.utils import load_pretrained

OUT_DIR = os.environ.get("SCRET_AD_EMB_DIR", os.path.join(RESULTS_ROOT, "ad_validation", "multimodel_embs"))
SCGPT_DIR = os.environ.get("SCGPT_CKPT_DIR", os.path.join(MODELS_ROOT, "scGPT-human"))
DATASETS = [
    ('mtg', os.path.join(AD_DATA_DIR, 'GSE220442', 'GSE220442_all6_visium.h5ad'), False),
    ('pfc', os.path.join(AD_DATA_DIR, 'GSE233208', 'GSE233208_human_pfc_visium.h5ad'), False),
    ('5xfad', os.path.join(AD_DATA_DIR, 'GSE233208', 'GSE233208_5xfad_visium.h5ad'), True),
]
os.makedirs(OUT_DIR, exist_ok=True)

class CSRScGPTDataset(Dataset):
    def __init__(self, X_csr, gene_ids, cls_id, pad_val):
        self.indptr = X_csr.indptr
        self.indices = X_csr.indices
        self.data = X_csr.data.astype(np.float32)
        self.n = X_csr.shape[0]
        self.gene_ids = gene_ids
        self.cls_id = cls_id
        self.pad_val = float(pad_val)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        s, e = self.indptr[idx], self.indptr[idx + 1]
        cols = self.indices[s:e]
        vals = self.data[s:e]
        pos = vals > 0
        cols, vals = cols[pos], vals[pos]
        if len(vals) == 0:
            genes = np.array([self.cls_id, self.gene_ids[0]], dtype=np.int64)
            values = np.array([self.pad_val, 1e-10], dtype=np.float32)
        else:
            genes = np.empty(len(cols) + 1, dtype=np.int64)
            genes[0] = self.cls_id
            genes[1:] = self.gene_ids[cols]
            values = np.empty(len(vals) + 1, dtype=np.float32)
            values[0] = self.pad_val
            values[1:] = vals
        return {
            'id': idx,
            'genes': torch.from_numpy(genes),
            'expressions': torch.from_numpy(values),
        }

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    vocab = GeneVocab.from_file(f'{SCGPT_DIR}/vocab.json')
    for s in ['<pad>', '<cls>', '<eoc>']:
        if s not in vocab:
            vocab.append_token(s)
    vocab.set_default_index(vocab['<pad>'])
    with open(f'{SCGPT_DIR}/args.json') as f:
        cfg = json.load(f)

    model = TransformerModel(
        ntoken=len(vocab), d_model=cfg['embsize'], nhead=cfg['nheads'], d_hid=cfg['d_hid'],
        nlayers=cfg['nlayers'], nlayers_cls=cfg['n_layers_cls'], n_cls=1, vocab=vocab,
        dropout=cfg['dropout'], pad_token=cfg['pad_token'], pad_value=cfg['pad_value'],
        do_mvc=True, do_dab=False, use_batch_labels=False, domain_spec_batchnorm=False,
        explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False,
    )
    load_pretrained(model, torch.load(f'{SCGPT_DIR}/best_model.pt', map_location='cpu'), verbose=False)
    model.cuda().eval()

    collator = DataCollator(
        do_padding=True,
        pad_token_id=vocab[cfg['pad_token']],
        pad_value=cfg['pad_value'],
        do_mlm=False,
        do_binning=True,
        max_length=1200,
        sampling=True,
        keep_first_n_tokens=1,
    )
    cls_id = vocab['<cls>']
    pad_id = vocab[cfg['pad_token']]
    pad_val = cfg['pad_value']

    for name, path, is_mouse in DATASETS:
        out_p = f'{OUT_DIR}/scgpt_{name}_embs.npy'
        if os.path.exists(out_p):
            print(f'[scGPT] {name} already exists, skipping.', flush=True)
            continue
        t0 = time.time()
        print(f'[scGPT] Loading {name}...', flush=True)
        a = ad.read_h5ad(path)
        if is_mouse:
            a.var_names = a.var_names.astype(str).str.upper()
            a.var_names_make_unique()
        # Exact kinhei/run_scgpt.py preprocessing: HVG 3000 seurat_v3 on raw counts
        sc.pp.highly_variable_genes(a, n_top_genes=3000, flavor='seurat_v3')
        a = a[:, a.var['highly_variable']].copy()
        in_vocab = [g in vocab for g in a.var_names.astype(str)]
        a = a[:, in_vocab].copy()
        gene_ids = np.array([vocab[g] for g in a.var_names.astype(str)], dtype=np.int64)
        X_csr = a.X.tocsr() if sp.issparse(a.X) else sp.csr_matrix(a.X)
        print(f'[scGPT] {name}: shape={X_csr.shape}, matched {len(gene_ids)} HVGs in vocab ({time.time()-t0:.1f}s)', flush=True)

        ds = CSRScGPTDataset(X_csr, gene_ids, cls_id, pad_val)
        dl = DataLoader(ds, batch_size=128, sampler=SequentialSampler(ds), collate_fn=collator, num_workers=4, pin_memory=True)
        embs = np.empty((len(ds), cfg['embsize']), dtype=np.float32)
        pos = 0
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for bi, batch in enumerate(dl):
                ig = batch['gene'].cuda(non_blocking=True)
                ex = batch['expr'].cuda(non_blocking=True)
                mask = ig.eq(pad_id)
                out = model._encode(ig, ex, src_key_padding_mask=mask)
                emb = out[:, 0, :].float().cpu().numpy()
                embs[pos:pos+len(emb)] = emb
                pos += len(emb)
                if bi % 200 == 0 or pos == len(ds):
                    print(f'  [scGPT] {name} {pos}/{len(ds)} ({time.time()-t0:.1f}s)', flush=True)
        embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
        assert not np.isnan(embs).any(), f'NaN in scGPT {name}'
        np.save(out_p, embs)
        print(f'[scGPT] Saved {out_p} shape={embs.shape} in {time.time()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
