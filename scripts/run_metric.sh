#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../quantitative_metrics"

python calulate_metrics_PBMC-Ding.py
python calulate_metrics_Pancreas.py
python calulate_metrics_Multi-Species.py
python calulate_metrics_Multi-Tech.py
python calulate_metrics_Tabula.py
