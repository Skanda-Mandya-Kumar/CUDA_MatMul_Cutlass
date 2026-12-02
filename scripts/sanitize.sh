#!/usr/bin/env bash
set -euo pipefail
compute-sanitizer --tool memcheck ./build/gemm tile16 37 53 29 1
compute-sanitizer --tool synccheck ./build/gemm tile16 37 53 29 1
compute-sanitizer --tool memcheck ./build/gemm tensor64 64 64 64 1
