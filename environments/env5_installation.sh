#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

eval "$(conda shell.bash hook)"
conda create -n env5 python=3.9 -y
conda activate env5

conda install -y cudatoolkit=11.7 -c pytorch -c nvidia
pip install -r "${SCRIPT_DIR}/env5_requirements.txt"
