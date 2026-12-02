#!/usr/bin/env bash
set -euo pipefail
for mode in naive tile8 tile16 tile32 simt tensor64 tensor128; do
  "${1:-./build/gemm}" "$mode" 64 64 64 3
done
for mode in naive tile8 tile16 tile32 simt; do
  "${1:-./build/gemm}" "$mode" 37 53 29 3
done
