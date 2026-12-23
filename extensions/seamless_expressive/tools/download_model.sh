#!/bin/bash
# Descarga facebook/seamless-expressive (modelo con acceso restringido: hay que
# pedir acceso en la pagina del modelo y usar un token con ese permiso).
set -euo pipefail
DEST="${1:-/home/michel/Proyectos/voxbridge_seamless_m4t/models/seamless-expressive}"
mkdir -p "$DEST"
hf download facebook/seamless-expressive --local-dir "$DEST"
