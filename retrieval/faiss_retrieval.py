import scanpy as sc
import numpy as np
import argparse
import faiss
import warnings
import scanpy as sc
import time
import matplotlib.pyplot as plt
from sklearn import metrics
import seaborn as sns
import random
import numpy as np

# Number of components for whitening
N_COMPONENTS = 128

# Number of clusters 
NLIST = 32
# Number of neighbours searched
N_PROBE = 4

# Use a single GPU
# TODO: implement faiss GPU     
# res = faiss.StandardGpuResources()

def similarity_search(args, embeddings, query_indexes, retrieve_indexes):
    """Exact manuscript FAISS IVF-Flat cosine retrieval (L2-normalized IP, nlist=32, nprobe=4)."""
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32).copy()
    DIMENSION = embeddings.shape[1]
    start = time.time()
    n_ref = len(retrieve_indexes)
    nlist = min(NLIST, max(1, n_ref // 39)) if n_ref < NLIST * 39 else NLIST
    if args.faiss_search in ('IP', 'cosine'):
        quantizer = faiss.IndexFlatIP(DIMENSION)
        index = faiss.IndexIVFFlat(quantizer, DIMENSION, nlist, faiss.METRIC_INNER_PRODUCT)
    elif args.faiss_search == 'L2':
        quantizer = faiss.IndexFlatL2(DIMENSION)
        index = faiss.IndexIVFFlat(quantizer, DIMENSION, nlist, faiss.METRIC_INNER_PRODUCT)
    else:
        raise ValueError(f"Unsupported faiss_search mode: {args.faiss_search}")

    # Preserve FAISS's deterministic default clustering seed (1234) for exact parity with benchmark results.
    faiss.normalize_L2(embeddings)
    index.train(embeddings[retrieve_indexes])
    index.add(embeddings[retrieve_indexes])

    print('Building index tree: ', time.time() - start)
    index.nprobe = min(N_PROBE, nlist)
    start = time.time()
    D, I = index.search(embeddings[query_indexes], args.retrieved_for_each_cell)

    return D, I
