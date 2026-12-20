#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"

echo "[1/5] Rebuilding Table 3 (Experiment 3: 5-seed occluded panoramas)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp3_table_and_fig.py"

echo "[2/5] Rebuilding Table 4 (Experiment 4: Dense multi-object 360-deg depth)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp4_table.py"

echo "[3/5] Rebuilding Table 5 (Experiment 5: Odometry drift & uncalibrated scale)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp5_table_and_fig.py"

echo "[4/6] Rebuilding Table 6 (Experiment 6: Real-world Holo360D scratch CNN + fair exposure baselines)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp6_table.py"

echo "[5/6] Rebuilding Table 7 (Experiment 7: Pretrained DINOv2 ViT-S/14 scaling on 18->6 unseen buildings)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp7_vit_table.py"

echo "[6/6] Compiling se3_360jepa.pdf (2 passes)..."
cd "${ROOT}/paper_se3_360jepa"
pdflatex -interaction=nonstopmode se3_360jepa.tex > /dev/null
pdflatex -interaction=nonstopmode se3_360jepa.tex | grep -E "Error|Undefined|Output written" || true
echo "Done: ${ROOT}/paper_se3_360jepa/se3_360jepa.pdf"
