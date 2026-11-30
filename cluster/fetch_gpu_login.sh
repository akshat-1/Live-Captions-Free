#!/bin/bash
# LOGIN node, downloads only: ONNX Runtime GPU 1.16.3 (CUDA 11.8 build, glibc-2.17 compatible)
# + the CUDA 11 / cuDNN 8 runtime libraries it needs, as pip wheels.
set -euo pipefail
W="$HOME/scratch/lcf_wheels_gpu"; mkdir -p "$W"
"$HOME/miniforge3/envs/venv_gpu/bin/python" -m pip download -q -d "$W" --only-binary=:all: \
  --platform manylinux2014_x86_64 --platform manylinux1_x86_64 --platform manylinux_2_17_x86_64 \
  --python-version 3.11 --implementation cp \
  "onnxruntime-gpu==1.16.3" "nvidia-cuda-runtime-cu11==11.8.89" "nvidia-cublas-cu11==11.11.3.6" \
  "nvidia-cufft-cu11==10.9.0.58" "nvidia-curand-cu11==10.3.0.86" "nvidia-cudnn-cu11==8.9.6.50" \
  "nvidia-cuda-nvrtc-cu11==11.8.89" --no-deps
ls -la "$W"; du -sh "$W"; echo GPU_FETCH_DONE
