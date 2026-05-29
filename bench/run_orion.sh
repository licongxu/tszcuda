#!/bin/bash
# Build tszcuda and benchmark vs classy_szlite on Orion GPU.
#
# Usage:
#   ./bench/run_orion.sh
#   ORION=lxu@orion CLASSY_SZLITE_DATA_DIR=/home/lxu/class_sz_data_directory ./bench/run_orion.sh

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
ORION="${ORION:-lxu@orion}"
CMBAGENT_ENV="/scratch/scratch-lxu/venv/cmbagent_env/bin/activate"
REMOTE_SCRATCH="/scratch/scratch-lxu"
DATA_PATH="${CLASSY_SZLITE_DATA_DIR:-${HMFAST_DATA_PATH:-/home/lxu/class_sz_data_directory}}"
CLASSY_LOCAL="${CLASSY_LOCAL:-/home/licongxu/software_packages/classy_szlite}"
RESULTS="$HERE/results"
OUT_REMOTE="${REMOTE_SCRATCH}/tszcuda_csl_results"
LOG="$HERE/run_orion.log"

mkdir -p "$RESULTS"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

echo "====================================================="
echo " tszcuda vs classy_szlite on $ORION"
echo " CLASSY_SZLITE_DATA_DIR=$DATA_PATH"
echo "====================================================="

(
  tar -C "$ROOT" -cf - .
  tar -C "$CLASSY_LOCAL" -cf - .
) | ssh -o BatchMode=yes "$ORION" "set -euo pipefail
TMP=\$(mktemp -d ${REMOTE_SCRATCH}/tszcuda_bench_XXXXXX)
mkdir -p \"\$TMP/classy_szlite\"
tar -C \"\$TMP\" -xf -
tar -C \"\$TMP/classy_szlite\" -xf -

source \"${CMBAGENT_ENV}\"
PY=\$(which python3)
export CLASSY_SZLITE_DATA_DIR=\"${DATA_PATH}\"
export CUDA_VISIBLE_DEVICES=0
export CUDACXX=/usr/local/cuda/bin/nvcc
export PATH=/usr/local/cuda/bin:\$PATH

pip install -e \"\$TMP/classy_szlite\" -q

cd \"\$TMP\"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
\$PY bench/export_classy_ref.py --out bench/results/ref.npz
\$PY bench/benchmark.py --data bench/results/ref.npz --lib build/libtszcuda.so --out bench/results/benchmark.json
\$PY bench/timing_experiments.py --data bench/results/ref.npz --lib build/libtszcuda.so \\
   --out bench/results/timing_experiments.json --plot bench/results/timing_experiments.png
\$PY bench/compare_classy_szlite.py --data bench/results/ref.npz --lib build/libtszcuda.so --out-dir bench/results

mkdir -p \"${OUT_REMOTE}\"
cp bench/results/benchmark.json bench/results/timing_experiments.json \\
   bench/results/timing_experiments.png bench/results/tszcuda_vs_classy_szlite.json \\
   bench/results/tszcuda_vs_classy_szlite.png bench/results/ref.npz \"${OUT_REMOTE}/\"
cat bench/results/benchmark.json
"

scp -o BatchMode=yes "$ORION:${OUT_REMOTE}/tszcuda_vs_classy_szlite.png" "$RESULTS/" 2>/dev/null || true
scp -o BatchMode=yes "$ORION:${OUT_REMOTE}/benchmark.json" "$RESULTS/benchmark.json" 2>/dev/null || true
scp -o BatchMode=yes "$ORION:${OUT_REMOTE}/benchmark.json" "$RESULTS/benchmark.remote.json" 2>/dev/null || true
scp -o BatchMode=yes "$ORION:${OUT_REMOTE}/timing_experiments.json" "$RESULTS/" 2>/dev/null || true
scp -o BatchMode=yes "$ORION:${OUT_REMOTE}/timing_experiments.png" "$RESULTS/" 2>/dev/null || true

echo "Wrote $RESULTS/benchmark.remote.json"
echo "====================================================="
