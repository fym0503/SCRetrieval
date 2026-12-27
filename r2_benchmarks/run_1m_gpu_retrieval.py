#!/usr/bin/env python
import os, sys, time, argparse
import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
AD_DATA_DIR = os.environ.get("SCRET_AD_DATA_DIR", os.path.join(DATA_ROOT, "ad_validation"))
REF_EMB_ROOT = os.environ.get("SCRET_AD_REF_EMB_DIR", os.path.join(AD_DATA_DIR, "reference_embedding"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--qry_npz', required=True)
    ap.add_argument('--out_npz', required=True)
    ap.add_argument('--ref_emb', default=None,
                    help='Path to 1M Focused AD Atlas reference embeddings .npy (defaults to $SCRET_AD_REF_EMB_DIR/<model>/embeds.npy)')
    ap.add_argument('--ref_obs', default=os.environ.get("SCRET_AD_REF_OBS", os.path.join(AD_DATA_DIR, "combined_reference_obs.csv.gz")),
                    help='Path to combined_reference_obs.csv.gz')
    ap.add_argument('--batch_size', type=int, default=1024)
    args = ap.parse_args()

    t0 = time.time()
    ref_path = args.ref_emb or os.path.join(REF_EMB_ROOT, args.model, 'embeds.npy')
    print(f'[{args.model}] Loading 1M reference from {ref_path}...', flush=True)
    obs = pd.read_csv(args.ref_obs)
    is_no = (obs['Disease'].astype(str).to_numpy() == 'NO')
    is_ad_np = (obs['Disease'].astype(str).to_numpy() == 'AD').astype(np.float32)
    cts_uniq, ct_codes = np.unique(obs['celltype'].astype(str).to_numpy(), return_inverse=True)

    ref = np.load(ref_path).astype(np.float32)
    norms = np.linalg.norm(ref, axis=1, keepdims=True)
    ref /= np.maximum(norms, 1e-12)
    print(f'[{args.model}] Ref loaded & L2-normalized: {ref.shape} ({time.time()-t0:.1f}s)', flush=True)

    device = torch.device('cuda')
    ref_no_t = torch.from_numpy(np.ascontiguousarray(ref[is_no])).to(device)
    ref_all_t = torch.from_numpy(np.ascontiguousarray(ref)).to(device)
    is_ad_t = torch.from_numpy(is_ad_np).to(device)
    ct_codes_t = torch.from_numpy(ct_codes.astype(np.int64)).to(device)
    del ref
    print(f'[{args.model}] Ref on GPU: NO={tuple(ref_no_t.shape)}, ALL={tuple(ref_all_t.shape)}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB', flush=True)

    # Accept either a consolidated .npz archive (keys: mtg, pfc, 5xfad) OR a directory of
    # per-cohort .npy files (<model>_{mtg,pfc,5xfad}_embs.npy) produced by extract_*_embs.py
    if os.path.isdir(args.qry_npz):
        qz = {
            ds: np.load(os.path.join(args.qry_npz, f"{args.model}_{ds}_embs.npy"))
            for ds in ("mtg", "pfc", "5xfad")
        }
    else:
        qz = np.load(args.qry_npz)
    out = {'ct_vocab': cts_uniq}
    bs = args.batch_size
    n_ct = len(cts_uniq)
    with torch.no_grad():
        for ds in ('mtg', 'pfc', '5xfad'):
            t_ds = time.time()
            q_np = qz[ds].astype(np.float32)
            q_np /= np.maximum(np.linalg.norm(q_np, axis=1, keepdims=True), 1e-12)
            n = q_np.shape[0]
            sim_h = np.empty(n, dtype=np.float32)
            sim_a = np.empty(n, dtype=np.float32)
            frac_ad = np.empty(n, dtype=np.float32)
            top_ct = np.empty(n, dtype=np.int32)
            for s in range(0, n, bs):
                e = min(n, s + bs)
                qt = torch.from_numpy(np.ascontiguousarray(q_np[s:e])).to(device)
                # 1. Healthy NO reference Top-50 mean cosine similarity
                d_no = torch.mm(qt, ref_no_t.t())
                vals_no, _ = torch.topk(d_no, 50, dim=1)
                sim_h[s:e] = vals_no.mean(dim=1).cpu().numpy()
                del d_no, vals_no
                # 2. All 1M reference Top-50
                d_all = torch.mm(qt, ref_all_t.t())
                vals_all, idx_all = torch.topk(d_all, 50, dim=1)
                sim_a[s:e] = vals_all.mean(dim=1).cpu().numpy()
                frac_ad[s:e] = is_ad_t[idx_all].mean(dim=1).cpu().numpy()
                # Majority-vote celltype on GPU via one-hot sum
                codes = ct_codes_t[idx_all]  # (B, 50)
                counts = torch.zeros((e - s, n_ct), dtype=torch.int32, device=device)
                counts.scatter_add_(1, codes, torch.ones_like(codes, dtype=torch.int32))
                top_ct[s:e] = counts.argmax(dim=1).cpu().numpy()
                del d_all, vals_all, idx_all, codes, counts
            out[f'{ds}_sim_healthy_top50'] = sim_h
            out[f'{ds}_sim_all_top50'] = sim_a
            out[f'{ds}_frac_AD_top50'] = frac_ad
            out[f'{ds}_top_ct_code'] = top_ct
            print(f'  [{args.model}] {ds:5s} (n={n}): sim_h={sim_h.mean():.4f}±{sim_h.std():.4f}, frac_AD={frac_ad.mean():.4f} ({time.time()-t_ds:.1f}s)', flush=True)

    np.savez_compressed(args.out_npz, **out)
    print(f'[{args.model}] Saved {args.out_npz} in {time.time()-t0:.1f}s total!', flush=True)

if __name__ == '__main__':
    main()
