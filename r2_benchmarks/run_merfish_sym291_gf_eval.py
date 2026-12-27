import sys, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
from transformers import BertModel, BertConfig

import os, sys
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
OUT = os.environ.get("SCRET_MERFISH_DIR", os.path.join(DATA_ROOT, "merfish_control"))
MER_H5 = os.environ.get("SCRET_MERFISH_H5AD", os.path.join(OUT, "X5704ADHC.h5ad"))
SCIM_DIR = os.environ.get("SCIMILARITY_MODEL_DIR", os.path.join(MODELS_ROOT, "scimilarity", "annotation_model_v1"))
SCGPT_REPO_DIR = os.environ.get("SCGPT_REPO_DIR", os.path.join(MODELS_ROOT, "scGPT"))
SCGPT_CKPT_DIR = os.environ.get("SCGPT_CKPT_DIR", os.path.join(MODELS_ROOT, "scGPT-human"))
GF_V1_DIR = os.environ.get("GENEFORMER_V1_DIR", os.path.join(MODELS_ROOT, "gf_v1_12L_30M"))
if not os.path.exists(os.path.join(GF_V1_DIR, "config.json")):
    for _sub in ("gf-12L-30M-i2048", "Geneformer-V1-10M"):
        if os.path.exists(os.path.join(GF_V1_DIR, _sub, "config.json")):
            GF_V1_DIR = os.path.join(GF_V1_DIR, _sub)
            break
sys.path.insert(0, os.path.join(REPO_ROOT, "quantitative_metrics"))

from metrics import evaluate_ranked_results
t0 = time.time()
D = GF_V1_DIR
DEVICE = torch.device("cuda")

cfg = BertConfig.from_pretrained(D)
gf = BertModel(cfg)
sd = torch.load(f"{D}/pytorch_model.bin", map_location="cpu")
gf.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("bert.")}, strict=False)
gf.cuda().eval()

def embed_tokens(tag):
    ts = time.time()
    z = np.load(f"{OUT}/gf_tok_{tag}.npz")
    toks, offsets, lens, pad_id = z["toks"], z["offsets"], z["lens"], int(z["pad_id"])
    n = len(lens)
    sort_idx = np.argsort(lens)
    embs = np.empty((n, cfg.hidden_size), dtype=np.float32)
    b = 0
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
        while b < n:
            bs = 256
            idx_b = sort_idx[b:b+bs]
            ml = int(lens[idx_b[-1]])
            ids = torch.full((len(idx_b), ml), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((len(idx_b), ml), dtype=torch.long, device="cuda")
            for r, ci in enumerate(idx_b):
                sq = toks[offsets[ci]:offsets[ci+1]]
                ids[r, :len(sq)] = torch.from_numpy(sq.astype(np.int64))
                mask[r, :len(sq)] = 1
            out = gf(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            hs = out.hidden_states[-2].float()
            m = mask.unsqueeze(-1).float()
            emb = (hs * m).sum(1) / m.sum(1).clamp(min=1.0)
            embs[idx_b] = emb.cpu().numpy().astype(np.float32)
            b += len(idx_b)
    print(f"  [GF emb {tag:12s}] n={n:6d} ({time.time()-ts:.1f}s)", flush=True)
    return embs

e_ref = embed_tokens("ref100k_291g")
e_inh = embed_tokens("inh_291g")
e_mer291 = embed_tokens("merfish_291g")
e_mer295 = embed_tokens("merfish")

lbls = np.load(f"{OUT}/gf_labels.npz", allow_pickle=True)
ref100k_ct = lbls["ref100k_ct"].astype(str)
ref100k_st = lbls["ref100k_st"].astype(str)
q_inh_ct = lbls["q_inh_ct"].astype(str)
q_mer_ct = lbls["q_mer_ct"].astype(str)

def eval_retrieval(ref_emb, qry_emb, ref_ct, qry_ct, ref_ba, k=50):
    r = np.ascontiguousarray(ref_emb, dtype=np.float32)
    q = np.ascontiguousarray(qry_emb, dtype=np.float32)
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    rt = torch.from_numpy(r).to(DEVICE, dtype=torch.float32)
    I_list = []
    with torch.no_grad():
        for s_i in range(0, len(q), 1024):
            qt = torch.from_numpy(q[s_i:s_i+1024]).to(DEVICE, dtype=torch.float32)
            _, top_i = torch.topk(torch.matmul(qt, rt.T), k, dim=1, largest=True, sorted=True)
            I_list.append(top_i.cpu().numpy())
    del rt; torch.cuda.empty_cache()
    I = np.concatenate(I_list, axis=0)
    ret_ct = ref_ct[I]
    matches = (ret_ct == qry_ct[:, None])
    N = len(qry_ct)
    all_lbls = np.unique(np.concatenate([qry_ct, ret_ct.ravel()]))
    lbl2i = {v: i for i, v in enumerate(all_lbls)}
    r_int = np.vectorize(lbl2i.get)(ret_ct).astype(np.int32)
    counts = np.zeros((N, len(all_lbls)), dtype=np.int32)
    np.add.at(counts, (np.repeat(np.arange(N), k), r_int.ravel()), 1)
    votes = all_lbls[np.argmax(counts, axis=1)]
    vote_acc = float((votes == qry_ct).mean())
    avg_acc = float(matches.mean())
    cum_hits = np.cumsum(matches, axis=1)
    ranks = np.arange(1, k + 1, dtype=np.float64)[None, :]
    n_hits = matches.sum(axis=1)
    map_val = float(np.where(n_hits > 0, ((cum_hits / ranks) * matches).sum(axis=1) / np.maximum(n_hits, 1), 0.0).mean())
    has_hit = matches.any(axis=1)
    first_hit = np.argmax(matches, axis=1)
    mrr = float(np.where(has_hit, 1.0 / (first_hit + 1.0), 0.0).mean())
    ret_ba = ref_ba[I]
    res = evaluate_ranked_results(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=k, alpha=0.5)
    ndcg = float(res["ndcg_mean"])
    comp_acc = float(np.mean([vote_acc, avg_acc, map_val, mrr, ndcg]))
    qry_classes = sorted(set(qry_ct))
    f1s, recs, per_ct = [], [], {}
    for c in qry_classes:
        tp = int(((votes == c) & (qry_ct == c)).sum())
        fp = int(((votes == c) & (qry_ct != c)).sum())
        fn = int(((votes != c) & (qry_ct == c)).sum())
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recs.append(rec); f1s.append(f1)
        per_ct[c] = round(float(rec), 4)
    return {
        "n_query": int(N), "VoteAcc@50": round(vote_acc, 4), "AvgAcc@50": round(avg_acc, 4),
        "MAP@50": round(map_val, 4), "MRR@50": round(mrr, 4), "nDCG@50": round(ndcg, 4),
        "Acc_Composite": round(comp_acc, 4), "Macro_F1": round(float(np.mean(f1s)), 4),
        "Balanced_Acc": round(float(np.mean(recs)), 4),
        "Norm_Entropy@50": round(float(res["normalized_entropy_mean"]), 4),
        "alpha_NDCG@50": round(float(res["alpha_ndcg_mean"]), 4),
        "per_ct_vote": per_ct,
    }

gf_res = []
for qn, qe, qct in [("sc_inhouse_panel_291g", e_inh, q_inh_ct),
                    ("ADHC1_MERFISH_291g", e_mer291, q_mer_ct),
                    ("ADHC1_MERFISH_295g", e_mer295, q_mer_ct)]:
    r = eval_retrieval(e_ref, qe, ref100k_ct, qct, ref100k_st, k=50)
    r.update({"setting": "Stratified_100k_Sym291", "model": "Geneformer-12L-30M", "query_condition": qn})
    print(f"  [Sym291 GF   ] {qn:22s}: Comp={r['Acc_Composite']:.4f} Vote={r['VoteAcc@50']:.4f} BalAcc={r['Balanced_Acc']:.4f} Oligo={r['per_ct_vote']['Oligodendrocyte']:.4f}", flush=True)
    gf_res.append(r)

json.dump(gf_res, open(f"{OUT}/results_sym291_gf.json", "w"), indent=2)
print(f"\n[SYM291 GPU2 DONE] Total elapsed: {time.time()-t0:.1f}s", flush=True)
