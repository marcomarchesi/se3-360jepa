#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${PYTHON:-}" ]]; then
  PY="${PYTHON}"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
else
  PY="python3"
fi

echo "[1/5] Rebuilding Table 3 (Experiment 3: 5-seed occluded panoramas)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp3_table_and_fig.py"

echo "[2/5] Rebuilding Table 4 (Experiment 4: Dense multi-object 360-deg depth)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp4_table.py"

echo "[3/5] Rebuilding Table 5 (Experiment 5: Odometry drift & uncalibrated scale)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp5_table_and_fig.py"

echo "[4/5] Rebuilding Table 6 (Experiment 6: Real-world Holo360D + fair exposure baselines)..."
"${PY}" "${ROOT}/paper_se3_360jepa/build_exp6_table.py"

echo "[5/5] Compiling se3_360jepa.pdf (2 passes)..."
cd "${ROOT}/paper_se3_360jepa"
pdflatex -interaction=nonstopmode se3_360jepa.tex > /dev/null
pdflatex -interaction=nonstopmode se3_360jepa.tex | grep -E "Error|Undefined|Output written" || true
echo "Done: ${ROOT}/paper_se3_360jepa/se3_360jepa.pdf"
