#!/usr/bin/env bash
set -euo pipefail

eval "$(conda shell.bash hook)"
conda create -n env3 python=3.10 -y
conda activate env3

pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install torchtext==0.16.0
pip install scgpt "flash-attn<1.0.5"  # flash-attn optional, recommended on CUDA GPUs
pip install wandb
