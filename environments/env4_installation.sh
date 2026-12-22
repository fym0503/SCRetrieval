#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

eval "$(conda shell.bash hook)"
conda create -n env4 python=3.10 -y
conda activate env4

pip install -r "${SCRIPT_DIR}/env4_requirements.txt"
