#!/bin/bash
# Compila tools/seamless_cli con el compilador de la imagen de Gufo (sin Gufo).
#   build_cli.sh [SALIDA]      (por defecto ./seamless_cli)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=$(realpath -m "${1:-./seamless_cli}")
IMAGE=${GUFO_IMAGE:-ghcr.io/gufo-org/toolboxes/gufo-runtime:latest}
CXX=$(podman run --rm "$IMAGE" sh -c 'ls /nix/store/*gcc-wrapper-*/bin/g++ | head -1')
mkdir -p "$(dirname "$OUT")"
podman run --rm --userns=keep-id:uid=1000,gid=1000 \
  -v "$HERE:/src:ro,z" -v "$(dirname "$OUT"):/out:z" "$IMAGE" \
  "$CXX" -std=gnu++20 -O3 -pthread -Wall -o "/out/$(basename "$OUT")" \
  /src/tools/${MAIN:-seamless_cli}.cpp /src/src/gguf_lite.cpp /src/src/tokenizer.cpp /src/src/kernels.cpp /src/src/transformer.cpp \
  /src/src/text_model.cpp /src/src/speech_encoder.cpp /src/src/seamless_model.cpp /src/src/t2u.cpp /src/src/vocoder.cpp /src/src/gpu_stub.cpp \
  ${EXTRA_SOURCES:-}
