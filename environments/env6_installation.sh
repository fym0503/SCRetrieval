#!/usr/bin/env bash
set -euo pipefail

eval "$(conda shell.bash hook)"
conda create -n env6 python=3.9.19 -y
conda activate env6

pip install Cell_BLAST==0.5.0
