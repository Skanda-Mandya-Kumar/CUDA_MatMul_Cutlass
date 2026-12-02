Install CUDA Toolkit and a compatible NVIDIA GPU. Clone CUTLASS v3.5.1 (legacy device GEMM API) and configure:
```sh
git clone --branch v3.5.1 https://github.com/NVIDIA/cutlass.git
cmake -S . -B build -DCUTLASS_DIR="$PWD/cutlass" -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build -j
bash tests/smoke.sh
python3 -m unittest discover -s tests
python3 scripts/sweep.py benchmarks/prefill.csv
```
Use the actual supported GPU architecture. SM80 Tensor Core configurations are the starting point; other architectures require compatibility validation.
