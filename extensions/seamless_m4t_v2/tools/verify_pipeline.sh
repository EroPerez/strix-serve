#!/bin/bash
# Verifica el pipeline completo (tokenizador, texto, voz a texto, T2U y vocoder)
# contra transformers, token a token.
#
#   verify_pipeline.sh HF_DIR GGUF AUDIO_DIR [--gpu]
#
#   HF_DIR     carpeta del modelo original (safetensors + config + spm)
#   GGUF       archivo generado con tools/seamless_to_gguf.py
#   AUDIO_DIR  carpeta con es.wav, en.wav y short.wav (WAV mono a 16 kHz)
#   --gpu      compila y prueba la variante con GPU (HIP)
#
# Necesita podman, la imagen de Gufo y una imagen con torch + transformers +
# sentencepiece (por defecto localhost/seamless-m4t-api:latest). Sin red. Usa
# SEAMLESS_CASES=carpeta para reutilizar los datos dorados ya generados.
set -euo pipefail
HF_DIR=$(realpath "$1"); GGUF=$(realpath "$2"); AUDIO=$(realpath "$3")
GPU=0; [ "${4:-}" = "--gpu" ] && GPU=1
HERE=$(cd "$(dirname "$0")/.." && pwd)
GUFO_IMAGE=${GUFO_IMAGE:-ghcr.io/gufo-org/toolboxes/gufo-runtime:latest}
REF_IMAGE=${REF_IMAGE:-localhost/seamless-m4t-api:latest}
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK"/{bin,out,ref}; chmod 777 "$WORK/out" "$WORK/ref"

if [ -n "${SEAMLESS_CASES:-}" ]; then
  echo "1/3 datos dorados reutilizados de $SEAMLESS_CASES"; REF=$(realpath "$SEAMLESS_CASES")
else
  echo "1/3 datos dorados de transformers (F32, varios minutos)"
  cp "$HERE/tools/reference_generate.py" "$WORK/ref_script.py"
  podman run --rm --network none --user 0 -v "$WORK:/w:z" -v "$HF_DIR:/model:ro,z" \
    -v "$AUDIO:/audio:ro,z" "$REF_IMAGE" python3 /w/ref_script.py /model /audio /w/ref >/dev/null
  REF="$WORK/ref"
fi

echo "2/3 compilar seamless_cli ($([ $GPU = 1 ] && echo GPU || echo CPU))"
if [ $GPU = 1 ]; then "$HERE/tools/build_cli_gpu.sh" "$WORK/bin/seamless_cli"; else "$HERE/tools/build_cli.sh" "$WORK/bin/seamless_cli"; fi

echo "3/3 comparar"
DEV=""; [ $GPU = 1 ] && DEV="--device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1"
CLI="podman run --rm -i -e SEAMLESS_M4T_NUM_BEAMS --userns=keep-id:uid=1000,gid=1000 $DEV -v $WORK/bin:/cli:ro,z \
 -v $(dirname "$GGUF"):/models:ro,z -v $AUDIO:/audio:ro,z -v $WORK/out:/out:z $GUFO_IMAGE /cli/seamless_cli"
python3 -I "$HERE/tools/check_pipeline.py" "$REF" "$CLI" "/models/$(basename "$GGUF")" /audio /out "$WORK/out"
