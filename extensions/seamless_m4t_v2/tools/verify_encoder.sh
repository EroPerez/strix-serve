#!/bin/bash
# Verifica el encoder de voz de la extension contra transformers, de extremo a
# extremo: construye la extension, la carga en `gufo serve asr`, envia un audio
# y compara cada etapa con la referencia de HuggingFace.
#
#   verify_encoder.sh HF_DIR GGUF AUDIO.wav [--q8]
#
#   HF_DIR  carpeta del modelo original (safetensors + config)
#   GGUF    archivo generado con tools/seamless_to_gguf.py
#   AUDIO   WAV mono a 16 kHz
#   --q8    tolerancia de cuantizacion Q8_0 en vez de la de F16
#
# Necesita podman, la imagen de Gufo y una imagen con torch + transformers
# (por defecto localhost/seamless-m4t-api:latest). No usa la red.
set -euo pipefail

HF_DIR=$(realpath "$1"); GGUF=$(realpath "$2"); AUDIO=$(realpath "$3")
FINAL_TOL=1e-4; [ "${4:-}" = "--q8" ] && FINAL_TOL=3e-2
HERE=$(cd "$(dirname "$0")/.." && pwd)
GUFO_IMAGE=${GUFO_IMAGE:-ghcr.io/gufo-org/toolboxes/gufo-runtime:latest}
REF_IMAGE=${REF_IMAGE:-localhost/seamless-m4t-api:latest}
WORK=$(mktemp -d); trap 'podman rm -f seamless-verify >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT
mkdir -p "$WORK"/{ref,got,ext,model,src}; chmod 777 "$WORK"/{ref,got}
ln "$GGUF" "$WORK/model/" 2>/dev/null || cp "$GGUF" "$WORK/model/"

echo "1/4 referencia de transformers"
cp "$HERE/tools/reference_encoder.py" "$WORK/ref_script.py"
podman run --rm --network none --user 0 -v "$WORK:/w:z" -v "$HF_DIR:/model:ro,z" \
  -v "$AUDIO:/audio.wav:ro,z" "$REF_IMAGE" \
  python3 /w/ref_script.py /model /audio.wav /w/ref 2>&1 | grep -E 'input_features|listo'

echo "2/4 construir la extension"
cp -r "$HERE" "$WORK/src/seamless_m4t_v2"
podman run --rm --userns=keep-id:uid=1000,gid=1000 -e GUFO_EXTENSIONS_DIR=/ext-out \
  -v "$WORK/src/seamless_m4t_v2:/src/seamless_m4t_v2:z" -v "$WORK/ext:/ext-out:z" \
  "$GUFO_IMAGE" gufo extension install /src/seamless_m4t_v2 --yes 2>&1 | grep -E 'Installed|error' || true

echo "3/4 servir y enviar el audio"
podman run -d --name seamless-verify --userns=keep-id:uid=1000,gid=1000 \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1 \
  -e GUFO_EXTENSIONS_DIR=/ext-out -e SEAMLESS_M4T_DUMP_DIR=/dump \
  -v "$WORK/ext:/ext-out:z" -v "$WORK/model:/m:ro,z" -v "$WORK/got:/dump:z" \
  -p 127.0.0.1:18091:8080 "$GUFO_IMAGE" \
  gufo serve --host 0.0.0.0 --port 8080 asr --model /m >/dev/null
for _ in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:18091/ready >/dev/null && break; sleep 1; done
curl -s -m 600 http://127.0.0.1:18091/v1/audio/transcriptions -F "file=@$AUDIO" \
  -F model=seamless-m4t-v2 | sed -E 's/.*"message":"([^"]*)".*/  \1/'

echo "4/4 comparar etapas"
python3 -I "$HERE/tools/compare_stages.py" "$WORK/ref" "$WORK/got" --final-tol "$FINAL_TOL"
