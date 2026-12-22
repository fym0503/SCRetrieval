#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

eval "$(conda shell.bash hook)"
conda create -n scretrieval-eval python=3.11 -y
conda activate scretrieval-eval

pip install -r "${SCRIPT_DIR}/requirements_eval.txt"
