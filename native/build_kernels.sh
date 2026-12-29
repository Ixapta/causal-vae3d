#!/bin/bash
# build_kernels.sh OUT_DIR [OPT_LEVEL] [build|sanitize]. A missing tool exits 3.
set -euo pipefail

out=${1:?output directory}
opt_level=${2:-3}
mode=${3:-build}
root=${BASH_SOURCE[0]%/*}
arches=(86 89 120 90a 100a)
[[ $opt_level =~ ^[0-3]$ && $mode =~ ^(build|sanitize)$ ]] || { echo "bad arguments" >&2; exit 2; }

need() { command -v "$1" >/dev/null || { echo "TOOLCHAIN_ABSENT: $1" >&2; exit 3; }; }
need nvcc

flags=("-O${opt_level}" -std=c++20 --fmad=false -Xptxas -v -Xcompiler "-fPIC,-ffp-contract=off" -DIXAPTA_WITH_CUDA)
for arch in "${arches[@]}"; do flags+=(-gencode "arch=compute_${arch},code=sm_${arch}"); done
nvcc "${flags[@]}" -shared -Xlinker "--version-script=$root/exports.map" -o "$out/libixapta_vae3d.so" \
	"$root"/src/*.cpp "$root/cuda/vae3d_cuda_backend.cu" 2>&1 | tee "$out/ptxas.log"

if [[ $mode == sanitize ]]; then
	need compute-sanitizer
	nvcc "-O${opt_level}" -std=c++20 -o "$out/abi" "$root/tests/test_vae3d_abi.cpp" "$out/libixapta_vae3d.so"
	for tool in memcheck racecheck; do
		LD_LIBRARY_PATH=$out compute-sanitizer --tool "$tool" --error-exitcode 1 "$out/abi" cuda
	done
fi
