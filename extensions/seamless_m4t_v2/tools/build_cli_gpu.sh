#!/bin/bash
# Compila tools/seamless_cli (o MAIN=seamless_server) CON GPU (HIP): gcc para la CPU, hipcc para gpu.hip.
#   build_cli_gpu.sh [SALIDA]      (por defecto ./seamless_cli_gpu)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=$(realpath -m "${1:-./seamless_cli_gpu}")
IMAGE=${GUFO_IMAGE:-ghcr.io/gufo-org/toolboxes/gufo-runtime:latest}
mkdir -p "$(dirname "$OUT")"
podman run --rm -e MAIN="${MAIN:-seamless_cli}" --userns=keep-id:uid=1000,gid=1000 \
  -v "$HERE:/src:ro,z" -v "$(dirname "$OUT"):/out:z" "$IMAGE" sh -c '
set -e
S=/nix/store
CXX=$(ls $S/*gcc-wrapper-*/bin/g++ | head -1)
CLR=$(ls -d $S/*-clr-10.1 | head -1); HB=$(ls -d $S/*-hipblas-10.1 | head -1)
HBC=$(ls -d $S/*-hipblas-common-10.1 | head -1); TC=$(ls -d $S/*-rocm-toolchain | head -1)
DL=$(ls -d $S/*-rocm-device-libs-24.0.0-rocm | head -1)
export HIP_PATH=$CLR ROCM_PATH=$CLR HIP_CLANG_PATH=$TC/bin
ARCH=${GUFO_HIP_ARCH:-gfx1151}
T=$(mktemp -d); cd /src/src
for f in ../tools/$MAIN gguf_lite tokenizer kernels transformer text_model speech_encoder seamless_model t2u vocoder; do
  $CXX -std=gnu++20 -O3 -pthread -w -c $f.cpp -o $T/$(basename $f).o
done
$CLR/bin/hipcc -w -O3 -std=c++20 --offload-arch=$ARCH --rocm-device-lib-path=$DL/amdgcn/bitcode \
  -I$HB/include -I$HBC/include -c gpu.hip -o $T/gpu.o
$CXX -pthread -o /out/'"$(basename "$OUT")"' $T/*.o -L$CLR/lib -L$HB/lib -lamdhip64 -lhipblas \
  -Wl,-rpath,$CLR/lib -Wl,-rpath,$HB/lib
'
