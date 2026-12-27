#!/bin/bash

# Example command:

# Define variables for all arguments
INPUT_ADATA=$1 # .adata file
OUTPUT_PATH=$2
PRETRAIN_MODEL=$3 # emb.npy file

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Run the Python script with the variable inputs
python "${SCRIPT_DIR}/run_gpt_ft.py" \
    --input_data "$INPUT_ADATA" \
    --pre_model "$PRETRAIN_MODEL" \
    --save_dir "$OUTPUT_PATH"