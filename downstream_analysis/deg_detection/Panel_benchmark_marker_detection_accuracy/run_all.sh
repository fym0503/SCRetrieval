#!/usr/bin/env bash
# Compute DEG marker recall, precision, aggregate across splits, and run statistical tests.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

python compute_detection_recall.py
python compute_detection_precision.py
python read.py
python statistical_tests.py
