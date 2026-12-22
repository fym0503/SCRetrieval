#!/bin/bash
set -euo pipefail
# Pancreas leave-one-platform-out retrieval (4 splits)
EMB_BASE="../data/Pancreas/embeddings"
if [ -d "../data/Pancreas/embeddings/Pancreas/embeddings" ]; then
    EMB_BASE="../data/Pancreas/embeddings/Pancreas/embeddings"
fi

for j in "cellplm" "geneformer" "scfoundation" "scgpt" "scimilarity" "scmulan" "uce"; do
    for ((i=1;i<=4;i+=1)); do
        python ../retrieval/main.py --input_adata "../data/Pancreas/pancreas.h5ad" \
            --input_embeddings "${EMB_BASE}/embeds_${j}.npy" \
            --method "$j" \
            --retrieved_for_each_cell 100 \
            --faiss_search L2 \
            --obs celltype,tech \
            --query_indexes "../data/Pancreas/split_${i}_query_index_method.npy" \
            --output_dir "../data/Pancreas/${j}_${i}_method_l2_norm"
    done
done

for j in "pca" "scvi" "linearscvi" "cellblast"; do
    for ((i=1;i<=4;i+=1)); do
        python ../retrieval/main.py --input_adata "../data/Pancreas/pancreas.h5ad" \
            --input_embeddings "${EMB_BASE}/${j}/method_${i}.npy" \
            --method "$j" \
            --retrieved_for_each_cell 100 \
            --faiss_search L2 \
            --obs celltype,tech \
            --query_indexes "../data/Pancreas/split_${i}_query_index_method.npy" \
            --output_dir "../data/Pancreas/${j}_${i}_method_l2_norm"
    done
done
