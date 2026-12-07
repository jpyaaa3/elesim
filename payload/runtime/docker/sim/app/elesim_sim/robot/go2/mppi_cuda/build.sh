#!/usr/bin/env bash
# Reproduce the packaged Linux x86-64 A6000 scorer with CUDA 12.8 and jaxlib 0.4.38.
set -euo pipefail
cd -- "$(dirname -- "$0")"
include_dir=${1:-$(python3 -c 'from jax.extend import ffi; print(ffi.include_dir())')}
nvcc -std=c++17 -O3 -arch=sm_86 --fmad=false -shared -I"$include_dir" \
    -Xcompiler -fPIC rollout.cu handler.cc -o score_sm86.so
strip --strip-unneeded score_sm86.so
