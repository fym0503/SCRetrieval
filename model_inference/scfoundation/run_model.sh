#!/usr/bin/env bash
# Wrapper for upstream scFoundation embedding extraction.
# Prerequisite: clone https://github.com/biomap-research/scFoundation and set SCFOUNDATION_DIR.
set -euo pipefail
SCFOUNDATION_DIR="${SCFOUNDATION_DIR:-./scFoundation}"
DATA_PATH="${1:-../../raw_data/Limb-Embryo/st.h5ad}"

if [ ! -f "${SCFOUNDATION_DIR}/model/get_embedding.py" ]; then
    echo "Error: ${SCFOUNDATION_DIR}/model/get_embedding.py not found." >&2
    echo "Clone upstream scFoundation first: git clone https://github.com/biomap-research/scFoundation.git" >&2
    exit 1
fi

(cd "${SCFOUNDATION_DIR}/model" && python get_embedding.py --data_path "${DATA_PATH}")
