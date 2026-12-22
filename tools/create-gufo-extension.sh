#!/bin/bash
#
# create-gufo-extension.sh - Automatiza la creación de extensiones para Gufo
#
# Uso:
#   ./create-gufo-extension.sh <nombre-extension> [opciones]
#
# Opciones:
#   --version VERSION        Versión inicial (default: 0.1.0)
#   --api-version VERSION    Versión mínima API Gufo (default: >= 0.1.12)
#   --author AUTHOR          Autor/maintainer
#   --license LICENSE        Licencia (default: MIT)
#   --capability CAP         Capacidad: text,image,audio,video,decision,rerank,embedding
#                           (se puede repetir múltiples veces)
#   --model-id ID            ID del modelo(s) a soportar
#   --gufo-dir DIR           Directorio del checkout de Gufo (para template)
#   --output DIR             Directorio de salida (default: ./extensions)
#
# Ejemplo:
#   ./create-gufo-extension.sh mi-modelo-imagen \
#     --author "Mi Nombre" \
#     --capability image \
#     --model-id mi-modelo-v1

set -e

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Funciones de utilidad
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Variables por defecto
EXTENSION_NAME=""
VERSION="0.1.0"
API_VERSION=">= 0.1.12"
AUTHOR=""
LICENSE="MIT"
CAPABILITIES=()
MODEL_IDS=()
GUFO_DIR=""
OUTPUT_DIR="./extensions"

# Parsear argumentos
while [[ $# -gt 0 ]]; do
    case $1 in
        --version)
            VERSION="$2"
            shift 2
            ;;
        --api-version)
            API_VERSION="$2"
            shift 2
            ;;
        --author)
            AUTHOR="$2"
            shift 2
            ;;
        --license)
            LICENSE="$2"
            shift 2
            ;;
        --capability)
            CAPABILITIES+=("$2")
            shift 2
            ;;
        --model-id)
            MODEL_IDS+=("$2")
            shift 2
            ;;
        --gufo-dir)
            GUFO_DIR="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            cat << EOF
Uso: $0 <nombre-extension> [opciones]

Opciones:
  --version VERSION        Versión inicial (default: 0.1.0)
  --api-version VERSION    Versión mínima API Gufo (default: >= 0.1.12)
  --author AUTHOR          Autor/maintainer
  --license LICENSE        Licencia (default: MIT)
  --capability CAP         Capacidad: text,image,audio,video,decision,rerank,embedding
                          (se puede repetir múltiples veces)
  --model-id ID            ID del modelo(s) a soportar
  --gufo-dir DIR           Directorio del checkout de Gufo (para template)
  --output DIR             Directorio de salida (default: ./extensions)

Ejemplo:
  $0 mi-modelo-imagen \\
    --author "Mi Nombre" \\
    --capability image \\
    --model-id mi-modelo-v1

Capacidades disponibles:
  text      - Generación de texto (chat, completions)
  image     - Generación y edición de imágenes
  audio     - Speech recognition (ASR) y síntesis (TTS)
  video     - Generación de video
  decision  - Modelos de decisión
  rerank    - Reranking de documentos
  embedding - Embeddings de texto
EOF
            exit 0
            ;;
        *)
            if [[ -z "$EXTENSION_NAME" ]]; then
                EXTENSION_NAME="$1"
            else
                log_error "Argumento desconocido: $1"
                exit 1
            fi
            shift
            ;;
    esac
done

# Validaciones
if [[ -z "$EXTENSION_NAME" ]]; then
    log_error "Debes especificar el nombre de la extensión"
    echo "Uso: $0 <nombre-extension> [opciones]"
    exit 1
fi

if [[ ${#CAPABILITIES[@]} -eq 0 ]]; then
    log_warning "No se especificaron capacidades. Se agregará 'text' por defecto."
    CAPABILITIES=("text")
fi

if [[ ${#MODEL_IDS[@]} -eq 0 ]]; then
    log_warning "No se especificaron model IDs. Usa el nombre de la extensión."
    MODEL_IDS=("$EXTENSION_NAME")
fi

# Normalizar nombre (snake_case)
EXTENSION_SNAKE=$(echo "$EXTENSION_NAME" | tr '[:upper:]' '[:lower:]' | tr ' ' '_' | tr '-' '_')
EXTENSION_CAMEL=$(echo "$EXTENSION_NAME" | sed 's/\(^[a-z]\)/\U\1/g' | sed 's/_\(.\)/\U\1/g')

log_info "Creando extensión: $EXTENSION_NAME"
log_info "Nombre interno: $EXTENSION_SNAKE"
log_info "Capacidades: ${CAPABILITIES[*]}"
log_info "Model IDs: ${MODEL_IDS[*]}"

# Crear directorio de salida
mkdir -p "$OUTPUT_DIR"
EXT_DIR="$OUTPUT_DIR/$EXTENSION_SNAKE"

if [[ -d "$EXT_DIR" ]]; then
    log_error "El directorio ya existe: $EXT_DIR"
    exit 1
fi

mkdir -p "$EXT_DIR"
cd "$EXT_DIR"

log_info "Directorio creado: $EXT_DIR"

# Intentar encontrar el template de Gufo
TEMPLATE_FOUND=false
if [[ -n "$GUFO_DIR" && -d "$GUFO_DIR/examples/extension_template" ]]; then
    TEMPLATE_SRC="$GUFO_DIR/examples/extension_template"
    TEMPLATE_FOUND=true
    log_info "Usando template desde: $TEMPLATE_SRC"
elif [[ -d "../gufo/examples/extension_template" ]]; then
    TEMPLATE_SRC="../gufo/examples/extension_template"
    TEMPLATE_FOUND=true
    log_info "Usando template desde: $TEMPLATE_SRC"
elif [[ -d "../../gufo/examples/extension_template" ]]; then
    TEMPLATE_SRC="../../gufo/examples/extension_template"
    TEMPLATE_FOUND=true
    log_info "Usando template desde: $TEMPLATE_SRC"
fi

if [[ "$TEMPLATE_FOUND" == true ]]; then
    log_info "Copiando template..."
    cp -r "$TEMPLATE_SRC"/* .
    log_success "Template copiado"
else
    log_warning "Template de Gufo no encontrado. Creando estructura básica..."
    
    # Crear estructura básica
    mkdir -p src include tests
    
    # extension.json básico
    cat > extension.json << EOF
{
  "name": "$EXTENSION_SNAKE",
  "version": "$VERSION",
  "api_version": "$API_VERSION",
  "registration_target": "gufo_${EXTENSION_SNAKE}",
  "entry": "register_${EXTENSION_SNAKE}",
  "providers": [],
  "targets": [],
  "depends": [],
  "options": [],
  "models": [],
  "packages": [],
  "licenses": [],
  "install_data": [],
  "runtime_libraries": []
}
EOF

    # extension.cmake básico
    cat > extension.cmake << EOF
# Extension: $EXTENSION_NAME
# Generated by create-gufo-extension.sh

gufo_extension_target(
  NAME gufo_${EXTENSION_SNAKE}
  SOURCES
    src/${EXTENSION_SNAKE}_model.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
)

# Agregar dependencias según capacidades
foreach(cap IN LISTS CAPABILITIES)
  if(cap STREQUAL "text")
    target_link_libraries(gufo_${EXTENSION_SNAKE} PRIVATE gufo::text)
  elseif(cap STREQUAL "image")
    target_link_libraries(gufo_${EXTENSION_SNAKE} PRIVATE gufo::image)
  elseif(cap STREQUAL "audio")
    target_link_libraries(gufo_${EXTENSION_SNAKE} PRIVATE gufo::asr gufo::tts)
  elseif(cap STREQUAL "video")
    target_link_libraries(gufo_${EXTENSION_SNAKE} PRIVATE gufo::video)
  elseif(cap STREQUAL "decision")
    target_link_libraries(gufo_${EXTENSION_SNAKE} PRIVATE gufo::decision)
  elseif(cap STREQUAL "rerank")
    target_link_libraries(gufo_${EXTENSION_SNAKE} PRIVATE gufo::rerank)
  elseif(cap STREQUAL "embedding")
    target_link_libraries(gufo_${EXTENSION_SNAKE} PRIVATE gufo::embeddings)
  endif()
endforeach()

# Tests
if(TARGET gufo_testing)
  gufo_extension_test(
    NAME ${EXTENSION_SNAKE}_tests
    SOURCES
      tests/test_${EXTENSION_SNAKE}.cpp
    LINK_LIBRARIES
      gufo_${EXTENSION_SNAKE}
      gufo_testing
  )
endif()
EOF

    # Código fuente básico
    cat > "src/${EXTENSION_SNAKE}_model.cpp" << EOF
// $EXTENSION_NAME - Gufo Extension
// Generated by create-gufo-extension.sh

#include <gufo/ext/extension.hpp>
#include <gufo/ext/registry.hpp>

// Incluir headers según capacidades
$(for cap in "${CAPABILITIES[@]}"; do
    case $cap in
        text) echo "#include <gufo/ext/text.hpp>";;
        image) echo "#include <gufo/ext/image.hpp>";;
        audio) echo "#include <gufo/ext/asr.hpp>"; echo "#include <gufo/ext/tts.hpp>";;
        video) echo "#include <gufo/ext/video.hpp>";;
        decision) echo "#include <gufo/ext/decision.hpp>";;
        rerank) echo "#include <gufo/ext/rerank.hpp>";;
        embedding) echo "#include <gufo/ext/embeddings.hpp>";;
    esac
done)

namespace gufo {
namespace ext {
namespace ${EXTENSION_SNAKE} {

// TODO: Implementar probe function
// bool probe_${EXTENSION_SNAKE}(const std::string& path) {
//   // Verificar archivos del modelo
//   return false;
// }

// TODO: Implementar factory function
// std::unique_ptr<Provider> create_${EXTENSION_SNAKE}(const Config& config) {
//   // Crear instancia del modelo
//   return nullptr;
// }

void register_${EXTENSION_SNAKE}(Registry& registry) {
  // TODO: Registrar providers
  // Para cada capacidad, registrar un provider:
  $(for cap in "${CAPABILITIES[@]}"; do
      case $cap in
          text) echo "  // registry.register_text_provider(\"${MODEL_IDS[0]}\", probe_${EXTENSION_SNAKE}, create_${EXTENSION_SNAKE});";;
          image) echo "  // registry.register_image_provider(\"${MODEL_IDS[0]}\", probe_${EXTENSION_SNAKE}, create_${EXTENSION_SNAKE});";;
          audio) echo "  // registry.register_asr_provider(\"${MODEL_IDS[0]}\", probe_${EXTENSION_SNAKE}, create_${EXTENSION_SNAKE});";;
          video) echo "  // registry.register_video_provider(\"${MODEL_IDS[0]}\", probe_${EXTENSION_SNAKE}, create_${EXTENSION_SNAKE});";;
          decision) echo "  // registry.register_decision_provider(\"${MODEL_IDS[0]}\", probe_${EXTENSION_SNAKE}, create_${EXTENSION_SNAKE});";;
          rerank) echo "  // registry.register_rerank_provider(\"${MODEL_IDS[0]}\", probe_${EXTENSION_SNAKE}, create_${EXTENSION_SNAKE});";;
          embedding) echo "  // registry.register_embedding_provider(\"${MODEL_IDS[0]}\", probe_${EXTENSION_SNAKE}, create_${EXTENSION_SNAKE});";;
      esac
  done)
}

} // namespace ${EXTENSION_SNAKE}
} // namespace ext
} // namespace gufo

// Entry point
extern "C" void register_${EXTENSION_SNAKE}(gufo::ext::Registry& registry) {
  gufo::ext::${EXTENSION_SNAKE}::register_${EXTENSION_SNAKE}(registry);
}
EOF

    # Test básico
    cat > "tests/test_${EXTENSION_SNAKE}.cpp" << EOF
// Tests para $EXTENSION_NAME
#include <gufo/testing.hpp>
#include <gufo/ext/registry.hpp>

TEST(${EXTENSION_CAMEL}, Registration) {
  gufo::ext::Registry registry;
  // TODO: Agregar tests
  SUCCEED() << "Extension registered successfully";
}

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
EOF

    log_success "Estructura básica creada"
fi

# Crear README
cat > README.md << EOF
# $EXTENSION_NAME

Extensión de Gufo para: ${CAPABILITIES[*]}

## Información

- **Versión**: $VERSION
- **API Gufo**: $API_VERSION
- **Autor**: ${AUTHOR:-No especificado}
- **Licencia**: $LICENSE

## Modelos soportados

$(for id in "${MODEL_IDS[@]}"; do echo "- \`$id\`"; done)

## Capacidades

$(for cap in "${CAPABILITIES[@]}"; do
    case $cap in
        text) echo "- **Text**: Generación de texto (chat, completions)";;
        image) echo "- **Image**: Generación y edición de imágenes";;
        audio) echo "- **Audio**: Speech recognition (ASR) y síntesis (TTS)";;
        video) echo "- **Video**: Generación de video";;
        decision) echo "- **Decision**: Modelos de decisión";;
        rerank) echo "- **Rerank**: Reranking de documentos";;
        embedding) echo "- **Embedding**: Embeddings de texto";;
    esac
done)

## Construcción

### Con Gufo en el árbol

\`\`\`bash
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=\$(pwd)
cmake --build --preset gpu-test --target gufo ${EXTENSION_SNAKE}_tests --parallel 4
ctest --preset gpu-full -R '^${EXTENSION_SNAKE}\.' --output-on-failure
\`\`\`

### Instalación

\`\`\`bash
gufo extension install .
gufo extension list
\`\`\`

## Desarrollo

### Estructura

\`\`\`
$EXTENSION_SNAKE/
├── extension.json          # Manifest de la extensión
├── extension.cmake         # Configuración de CMake
├── src/
│   └── ${EXTENSION_SNAKE}_model.cpp  # Código fuente principal
├── tests/
│   └── test_${EXTENSION_SNAKE}.cpp   # Tests
└── README.md
\`\`\`

### Próximos pasos

1. **Implementar probes**: Funciones que verifican si los archivos del modelo son válidos
2. **Implementar factories**: Funciones que crean instancias del modelo
3. **Registrar providers**: En \`register_${EXTENSION_SNAKE}()\`
4. **Agregar tests**: Probar carga, inferencia y casos edge
5. **Documentar**: Agregar ejemplos de uso y requisitos

## Referencias

- [Gufo Extension Guide](https://gufo.blog/docs/development/writing-extensions)
- [Extension API](https://gufo.blog/docs/development/extension-api)
- [Extension Template](https://github.com/gufo-org/gufo/tree/main/examples/extension_template)
- [Extension Registry](https://github.com/gufo-org/gufo-extension)

## Licencia

$LICENSE

---
*Generado con create-gufo-extension.sh*
EOF

log_success "README.md creado"

# Crear .gitignore
cat > .gitignore << EOF
build/
*.o
*.so
*.dylib
*.dll
.cache/
compile_commands.json
EOF

log_success ".gitignore creado"

# Inicializar git si no existe
if [[ ! -d .git ]]; then
    git init -q
    git add .
    git commit -q -m "Initial extension structure for $EXTENSION_NAME"
    log_success "Repositorio git inicializado"
fi

log_success ""
log_success "Extensión creada exitosamente en: $EXT_DIR"
log_success ""
log_info "Próximos pasos:"
log_info "  1. cd $EXT_DIR"
log_info "  2. Edita src/${EXTENSION_SNAKE}_model.cpp"
log_info "  3. Implementa probe y factory functions"
log_info "  4. Registra tus providers en register_${EXTENSION_SNAKE}()"
log_info "  5. Agrega tests en tests/test_${EXTENSION_SNAKE}.cpp"
log_info "  6. Compila con: cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=\$(pwd)"
log_info ""
log_info "Para más información: https://gufo.blog/docs/development/writing-extensions"