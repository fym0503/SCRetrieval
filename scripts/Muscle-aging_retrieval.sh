#!/bin/bash
set -euo pipefail
DATA_DIR="../data/Muscle-Aging"
if [ ! -d "${DATA_DIR}" ] && [ -d "../data/Muscle-aging" ]; then
    DATA_DIR="../data/Muscle-aging"
fi

for cross in "human_mouse" "mouse_human"; do
IFS="_" read -r species1 species2 <<< "$cross"
for method in "cellplm" "geneformer" "scfoundation" "scgpt" "scimilarity" "scmulan" "uce"; do
python ../retrieval/main.py --input_adata "${DATA_DIR}/${species1}.h5ad" \
    --paired_adata "${DATA_DIR}/${species2}.h5ad" \
    --input_embeddings "${DATA_DIR}/embeddings/${species1}_clean_${method}.npy" \
    --pair_embeddings "${DATA_DIR}/embeddings/${species2}_clean_${method}.npy" \
    --method "${method}" \
    --retrieved_for_each_cell 100 \
    --faiss_search L2 \
    --norm no \
    --has_paired_data \
    --obs assay,cell_type \
    --output_dir "${DATA_DIR}/${cross}/${method}"
done
done

for cross in "human_mouse" "mouse_human"; do
IFS="_" read -r species1 species2 <<< "$cross"
for method in "pca" "scvi" "linearscvi" "cellblast"; do
python ../retrieval/main.py --input_adata "${DATA_DIR}/${species1}.h5ad" \
    --paired_adata "${DATA_DIR}/${species2}.h5ad" \
    --input_embeddings "${DATA_DIR}/embeddings/${cross}_${method}/${species1}_clean_${method}.npy" \
    --pair_embeddings "${DATA_DIR}/embeddings/${cross}_${method}/${species2}_clean_${method}.npy" \
    --method "${method}" \
    --retrieved_for_each_cell 100 \
    --faiss_search L2 \
    --norm no \
    --has_paired_data \
    --obs assay,cell_type \
    --output_dir "${DATA_DIR}/${cross}/${method}"
done
done
