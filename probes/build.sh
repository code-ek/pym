#!/bin/sh
# build.sh - compile all probes into ./bin (or $1). Usage: sh build.sh [outdir] [sm_arch]
# Example for the A10 node: sh build.sh bin sm_86      Example on Colab T4: sh build.sh bin sm_75
# run_all.py does the same thing itself (in parallel), this script is for doing it by hand.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/bin}
ARCH=${2:-sm_86}
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
CUDA_HOME=$(dirname "$(dirname "$NVCC")")
mkdir -p "$OUT"
cd "$HERE"
for p in p1_m0 p2_zerocopy p3_copy p4b_cpu_gpu_flag p5_launch; do
  echo "nvcc $p ($ARCH)"
  "$NVCC" -O2 -std=c++17 -arch=$ARCH -lineinfo -o "$OUT/$p" "$p.cu"
done
echo "nvcc p1b_streamops (needs -lcuda, stub library is fine for linking)"
"$NVCC" -O2 -std=c++17 -arch=$ARCH -o "$OUT/p1b_streamops" p1b_streamops.cu -L"$CUDA_HOME/lib64/stubs" -lcuda || echo "p1b_streamops failed to build (non fatal)"
echo "g++ p4a_cpu_membw"
${CXX:-g++} -O3 -march=native -std=c++17 -pthread -o "$OUT/p4a_cpu_membw" p4a_cpu_membw.cpp
echo "built into $OUT"
