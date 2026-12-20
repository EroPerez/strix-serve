#!/bin/sh
# instalador de strix-serve
#
# Mete todo en una carpeta del home (~/.strix-serve, o la que digas con
# --home) y deja cada motor con lo suyo:
#
#   ~/.strix-serve/
#   |-- bin/strix-serve          el binario
#   |-- bin/completion.zsh       autocompletado de zsh
#   |-- state/                   estado y secretos del stack
#   |-- engines/gufo/models/     los GGUF
#   |-- engines/gufo/config      configuracion propia de gufo (KEY=VALUE)
#   |-- engines/halogen/models/  los .hgn
#   `-- engines/halogen/config   configuracion propia de halogen
#
# Mueve los modelos que ya existieran, copia el estado, regenera las units
# con las rutas nuevas y vuelve a levantar el stack si estaba corriendo.
#
# Uso: ./install.sh [--home DIR] [--no-start] [--no-shell] [--yes]
#
#   --home DIR    donde instalar (por defecto ~/.strix-serve)
#   --no-start    no vuelve a levantar el stack al terminar (si estaba
#                 corriendo, se para sí o sí: los modelos se mueven)
#   --no-shell    no toca ~/.zshrc
#   --yes         no pregunta nada

set -eu

ORIGEN=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DESTINO=${STRIX_SERVE_HOME:-"$HOME/.strix-serve"}
ARRANCAR=1
SHELL_FICHEROS=1
PREGUNTAR=1

while [ $# -gt 0 ]; do
  case $1 in
    --home)
      [ $# -ge 2 ] || { echo "--home necesita un directorio" >&2; exit 2; }
      DESTINO=$2
      shift 2
      ;;
    --no-start) ARRANCAR=0; shift ;;
    --no-shell) SHELL_FICHEROS=0; shift ;;
    --yes|-y)   PREGUNTAR=0; shift ;;
    -h|--help)  sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "opcion desconocida: $1" >&2; exit 2 ;;
  esac
done

BIN=$DESTINO/bin/strix-serve
STATE=$DESTINO/state
GUFO=$DESTINO/engines/gufo
HALO=$DESTINO/engines/halogen
ORIG_MODELS=${GUFO_MODELS:-"$HOME/gufo/models"}
ORIG_HALO=${HALOGEN_MODELS:-"$HOME/halogen-models"}

# ------------------------------------------------------------------ utilidades
if [ -t 1 ] && command -v tput >/dev/null 2>&1 && [ -n "${TERM:-}" ]; then
  VERDE=$(tput setaf 2 2>/dev/null || true)
  AMARILLO=$(tput setaf 3 2>/dev/null || true)
  ROJO=$(tput setaf 1 2>/dev/null || true)
  NEGRI=$(tput bold 2>/dev/null || true)
  FIN=$(tput sgr0 2>/dev/null || true)
else
  VERDE='' AMARILLO='' ROJO='' NEGRI='' FIN=''
fi
ok()    { printf '%s==>%s %s\n' "$VERDE" "$FIN" "$*"; }
aviso() { printf '%saviso:%s %s\n' "$AMARILLO" "$FIN" "$*"; }
fallo() { printf '%serror:%s %s\n' "$ROJO" "$FIN" "$*" >&2; exit 1; }

# sí/no; con --yes o sin terminal, si
pregunta() {
  [ "$PREGUNTAR" = 1 ] || return 0
  [ -t 0 ] || return 0
  printf '%s [s/N] ' "$1"
  read -r respuesta </dev/tty || respuesta=n
  case $respuesta in s|S|si|yes) return 0 ;; *) return 1 ;; esac
}

printf '%sInstalando strix-serve en %s%s\n\n' "$NEGRI" "$DESTINO" "$FIN"

# ------------------------------------------------------------- que hay arriba
ARRIBA=0
for u in stack-gufo stack-litellm stack-db stack-webui; do
  if systemctl --user is-active --quiet "$u" 2>/dev/null; then ARRIBA=1; fi
done

if [ "$ARRIBA" = 1 ] && [ "$ARRANCAR" = 1 ]; then
  if ! pregunta "El stack esta corriendo. Voy a pararlo, mover los modelos a $DESTINO y volverlo a levantar (el modelo tarda unos minutos en recargar). Sigo?"; then
    aviso "cancelado: no se ha tocado nada"
    exit 0
  fi
fi

# ------------------------------------------------------------------- binario
if [ ! -f "$ORIGEN/strix-serve.exe" ]; then
  if command -v cosmocc >/dev/null 2>&1 && [ -f "$ORIGEN/strix-serve.c" ]; then
    ok "no hay binario; compilo con cosmocc (tarda un poco)"
    if command -v make >/dev/null 2>&1 && [ -f "$ORIGEN/Makefile" ]; then
      make -C "$ORIGEN" strix-serve.exe
    else
      cosmocc -O2 -o "$ORIGEN/strix-serve.exe" "$ORIGEN/strix-serve.c"
    fi
  else
    ok "no hay binario ni cosmocc; descargo la ultima release de GitHub"
    URL="https://github.com/EroPerez/strix-serve/releases/latest/download/strix-serve.exe"
    if ! curl -fsSL -o "$ORIGEN/strix-serve.exe" "$URL"; then
      rm -f "$ORIGEN/strix-serve.exe"
      fallo "no se pudo descargar $URL; descarga la release o instala cosmocc"
    fi
    chmod +x "$ORIGEN/strix-serve.exe"
  fi
fi

# ------------------------------------------------------------------- arbol
ok "creo el arbol de directorios"
mkdir -p "$DESTINO/bin" "$STATE" "$GUFO/models" "$HALO/models"

# ------------------------------------------------------------------ parar
if [ "$ARRIBA" = 1 ]; then
  ok "paro el stack"
  for u in stack-webui stack-litellm stack-gufo stack-db; do
    systemctl --user stop "$u" >/dev/null 2>&1 || true
  done
fi

# ------------------------------------------------------------------ migrar
# Los modelos se MOVER, no enlazar: podman no sigue enlaces simbolicos en los
# origenes de los volumenes. Si el destino ya tiene cosas, no se toca nada.
migrar_dir() {
  src=$1; dst=$2; nombre=$3
  [ -d "$src" ] || return 0
  if [ -n "$(ls -A "$dst" 2>/dev/null)" ]; then
    aviso "$nombre: el destino ya tenia cosas ($dst); no lo toco"
    return 0
  fi
  rmdir "$dst" 2>/dev/null || true
  ok "$nombre: muevo $src -> $dst"
  mv "$src" "$dst" || { aviso "$nombre: no se pudo mover; hazlo a mano"; return 0; }
}

migrar_dir "$ORIG_MODELS" "$GUFO/models" "modelos de gufo"
migrar_dir "$ORIG_HALO" "$HALO/models" "modelos de halogen"

# Estado y secretos: se COPIAN (son pequenos) y el original se queda por si
# aun usas gufo-stack. strix-serve usa ya los de state/.
COPIADOS=''
for f in model extra contexts chat lan autostart .env litellm.yaml \
         db.env litellm.env webui.env engine halo-model served npu port \
         components profiles; do
  if [ -f "$ORIGEN/$f" ] && [ ! -e "$STATE/$f" ]; then
    cp -p "$ORIGEN/$f" "$STATE/$f"
    COPIADOS="$COPIADOS $f"
  fi
done
[ -n "$COPIADOS" ] && ok "estado: copio$COPIADOS a state/"

# ------------------------------------------------- configuracion por motor
escribe_config() {
  dir=$1; motor=$2
  [ -f "$dir/config" ] && return 0
  cat > "$dir/config"
  ok "configuracion de $motor: creo $dir/config"
}

escribe_config "$GUFO" gufo <<'EOF'
# Configuracion propia de gufo: una variable KEY=VALUE por linea.
# Se inyecta en el contenedor al levantar el motor (# para comentarios).
# CACHE_RAM_BYTES y NO_DRAFT tambien los lee el generador de la unidad;
# una variable no vacia en el entorno de la CLI prevalece para ese uso.
# CACHE_RAM_BYTES solo limita la cache cuando hay varias instancias.
# CACHE_RAM_BYTES=4294967296
# NO_DRAFT=1
EOF

escribe_config "$HALO" halogen <<'EOF'
# Configuracion propia de halogen: una variable KEY=VALUE por linea.
# Se inyecta en el contenedor al levantar el motor (# para comentarios).
# Manda sobre lo que fija strix-serve.
# HALOGEN_CTX=262144
# HALOGEN_KV_POOL_POSITIONS=524288
# HALOGEN_API_KEY=
# HALOGEN_NPU_MODELS=decider-0.8b,qwen3-embedding-0.6b
EOF

# ------------------------------------------------------------------ binario
ok "instalo el binario y el autocompletado"
cp "$ORIGEN/strix-serve.exe" "$BIN"
chmod +x "$BIN"
[ -f "$ORIGEN/completion.zsh" ] && cp "$ORIGEN/completion.zsh" "$DESTINO/bin/completion.zsh"

# ------------------------------------------------------------- shell (zsh)
if [ "$SHELL_FICHEROS" = 1 ] && [ -f "$HOME/.zshrc" ]; then
  if grep -q "bin/strix-serve" "$HOME/.zshrc" 2>/dev/null; then
    ok "zsh: ya estaba configurado"
  else
    ok "zsh: anado el alias y el autocompletado a ~/.zshrc"
    {
      printf '\n# strix-serve\n'
      printf 'alias strix-serve="%s"\n' "$BIN"
      printf 'source "%s"\n' "$DESTINO/bin/completion.zsh"
    } >> "$HOME/.zshrc"
  fi
fi

# ------------------------------------------------- volver a levantar el stack
if [ "$ARRIBA" = 1 ] && [ "$ARRANCAR" = 1 ]; then
  MOTOR=$(cat "$STATE/engine" 2>/dev/null || echo gufo)
  MOT=$(cat "$STATE/model" 2>/dev/null || true)
  if [ "$MOTOR" = halogen ]; then
    ok "levanto halogen (la primera vez descarga los pesos)"
    "$BIN" up --halogen || aviso "halogen no arranco; mira: $BIN logs"
  elif [ -n "$MOT" ]; then
    ok "levanto gufo con $MOT"
    "$BIN" up "$MOT" || aviso "gufo no arranco; mira: $BIN logs"
  else
    aviso "no se que modelo habia; levantalo a mano: $BIN up"
  fi
elif [ "$ARRIBA" = 1 ]; then
  aviso "el stack estaba corriendo y con --no-start se queda parado; levantalo con: $BIN up"
fi

# ------------------------------------------------------------------- doctor
printf '\n'
"$BIN" doctor || aviso "el doctor ha encontrado problemas; revisa las lineas [error]"

printf '\n%sInstalado.%s\n' "$NEGRI" "$FIN"
printf '  binario:  %s\n' "$BIN"
printf '  estado:   %s\n' "$STATE"
printf '  gufo:     %s\n' "$GUFO"
printf '  halogen:  %s\n' "$HALO"
printf '\nAbre una terminal nueva (o: source ~/.zshrc) y usa: strix-serve status\n'
if [ ! -d "$ORIG_MODELS" ]; then
  printf '\nNota: gufo-stack ya no encuentra los modelos. Si lo usas, hazlo con:\n'
  printf '  GUFO_MODELS=%s gufo-stack up\n' "$GUFO/models"
fi
