#!/usr/bin/env bash
set -euo pipefail
ncu --set full --target-processes all --launch-skip 3 --launch-count 1 ./build/gemm "${1:-tensor64}" "${2:-512}" "${3:-4096}" "${4:-4096}" 1
