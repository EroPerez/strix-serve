# Referencia de comandos de strix-serve

Referencia completa de cada comando, sus opciones y cómo se usan.
Fuente: `strix-serve.c` (función `usage()`, `main()` y `cmd_*`) y `README.md`.

---

## Índice

1. [Estructura de directorios](#estructura-de-directorios)
2. [Arranque y parada](#arranque-y-parada)
   - [strix-serve (menú interactivo)](#strix-serve-menú-interactivo)
   - [strix-serve up](#strix-serve-up)
   - [strix-serve switch](#strix-serve-switch)
   - [strix-serve down](#strix-serve-down)
   - [strix-serve status](#strix-serve-status)
   - [strix-serve ps](#strix-serve-ps)
   - [strix-serve logs](#strix-serve-logs)
   - [strix-serve metrics](#strix-serve-metrics)
   - [strix-serve doctor](#strix-serve-doctor)
   - [strix-serve runtime](#strix-serve-runtime)
3. [Modelos](#modelos)
   - [strix-serve models](#strix-serve-models)
   - [strix-serve install](#strix-serve-install)
   - [strix-serve install hf](#strix-serve-install-hf-repos-de-hugging-face-con-revision-fijada)
   - [strix-serve use](#strix-serve-use)
   - [strix-serve rm](#strix-serve-rm)
   - [strix-serve add](#strix-serve-add)
   - [strix-serve remove](#strix-serve-remove)
   - [Modelos propios](#modelos-propios)
4. [Extensiones de gufo](#extensiones-de-gufo)
   - [dónde se instalan](#dónde-se-instalan)
   - [strix-serve gufo](#strix-serve-gufo)
   - [strix-serve gufo extension install](#strix-serve-gufo-extension-install)
   - [strix-serve gufo extension list](#strix-serve-gufo-extension-list)
   - [flujo completo de instalación](#flujo-completo-de-instalación)
   - [installed.json](#installedjson)
5. [Crear una extensión nueva](#crear-una-extensión-nueva)
   - [create-gufo-extension.sh (en EroPerez/gufo-extensions)](#create-gufo-extensionsh-en-eroperezgufo-extensions)
   - [estructura generada](#estructura-generada)
   - [compilar y probar](#compilar-y-probar)
6. [Componentes del stack](#componentes-del-stack)
   - [strix-serve component](#strix-serve-component)
   - [strix-serve chat](#strix-serve-chat)
   - [strix-serve lan](#strix-serve-lan)
   - [strix-serve keys](#strix-serve-keys)
7. [Perfiles](#perfiles)
   - [strix-serve profiles](#strix-serve-profiles)
8. [Publicación](#publicación)
   - [strix-serve share](#strix-serve-share)
   - [strix-serve unshare](#strix-serve-unshare)
9. [Arranque automático y versión](#arranque-automático-y-versión)
   - [strix-serve autostart](#strix-serve-autostart)
   - [strix-serve version](#strix-serve-version)
   - [strix-serve update](#strix-serve-update)
10. [Variables de entorno](#variables-de-entorno)
11. [Notas y restricciones](#notas-y-restricciones)

---

## Estructura de directorios

Todo vive bajo `STRIX_SERVE_HOME` (o `STRIX_SERVE_DIR`, nombre anterior) o, por
defecto, `~/.strix-serve`:

```
~/.strix-serve/
├── bin/                          # el binario strix-serve
├── state/                        # estado y secretos
│   ├── .env                      # variables de entorno del stack
│   ├── model                     # modelo principal elegido
│   ├── engine                    # motor activo (gufo | halogen)
│   ├── extra, contexts, chat, lan, npu,
│   ├── profiles, served, port    # estado de componentes y opciones
│   └── halo-model                # último modelo de halogen
└── engines/
    ├── gufo/
    │   ├── models/               # modelos de gufo (y propios)
    │   │   └── installed.json    # registro de modelos instalados
    │   └── extensions/           # EXTENSIONES DE GUFO INSTALADAS
    │       └── installed.json    # registro de extensiones instaladas
    └── halogen/
        └── models/               # checkpoints de halogen (.hgn, .gguf, …)
```

Las unidades de quadlet/podman se escriben en `~/.config/containers/systemd`.

---

## Arranque y parada

### strix-serve (menú interactivo)

```
strix-serve
```

Sin argumentos abre el menú interactivo: elige modelos, contexto y si se
levanta el chat. También acepta forma directa:

```
strix-serve up all                  # levanta todo lo que hubiera elegido
strix-serve up qwen27-q4:128k ...   # modelos con contexto opcional (:32k, :128k, :1m)
```

### strix-serve up

Levanta el stack (motor + API + componentes opcionales).

```
strix-serve up [modelos...] [opciones]
```

**Selección de motor y modelos:**

| Forma | Efecto |
|---|---|
| `strix-serve up` | repite el motor que estaba, con su último modelo |
| `strix-serve up <modelo>` | vuelve a gufo con ese modelo |
| `strix-serve up all` \| `<id>[:128k]...` | levanta varios modelos a la vez, contexto opcional por modelo |
| `strix-serve up gufo` \| `halogen` | cambia de motor con su último modelo |
| `strix-serve up --halogen [repo_o_hgn]` | usa halogen (Qwen3.8-Flash-Next en Strix Halo) |

**Modos de gufo** (cada uno arranca el servidor solo con esas capacidades):

```
strix-serve up --gufo --llm         # chat, completions
strix-serve up --gufo --image       # generación/edición de imágenes
strix-serve up --gufo --audio       # audio (alias de los modos tts/asr)
strix-serve up --gufo --tts         # texto a voz
strix-serve up --gufo --asr         # reconocimiento de voz
strix-serve up --gufo --embedding   # embeddings
strix-serve up --gufo --rerank      # reranking
strix-serve up --gufo --decision    # decisiones
strix-serve up --gufo --video       # modo video
```

**Opciones:**

| Opción | Descripción |
|---|---|
| `-c <ctx>` / `--ctx <ctx>` | mismo contexto para todos los modelos: `32k`, `128k`, `1m` o número de tokens (máx. `1m`) |
| `--profile <n>` | arranca con el perfil `strix-serve profiles` |
| `--port <n>` | puerto de la API (8080 por defecto) |
| `--npu` | modelos pequeños en la NPU (solo halogen) |
| `--chat` / `--no-chat` | levanta o no el chat (Open WebUI); sin ninguna de las dos, pregunta |
| `--dry-run` | imprime la unidad del motor y no arranca ni deja huella |
| `--force`, `-y`, `--yes` | no pregunta: libera la GPU si hace falta |
| `--halo-model` / `--model` | modelo de halogen |

**Contexto por modelo** (con el menú de `up`): para cada modelo elegido
pregunta el contexto; Enter deja el que tenía (256k la primera vez).

| Modelo | Máximo |
|---|---|
| `qwen4-35b-a3b-q4` | 1m (cargó; reserva unos 23 GB para el contexto) |
| `qwen27-q4` | 256k (con más, Gufo no lo carga) |
| otros | sin probar |

Con Qwen4 a 1m puede que no quepa un segundo modelo.

### strix-serve switch

```
strix-serve switch <perfil>
```

Detiene el stack actual y arranca con un perfil guardado con
`strix-serve profiles add`.

### strix-serve down

```
strix-serve down
```

Para todo el stack (gufo/halogen y componentes). Útil antes de instalar
extensiones o hacer benches.

### strix-serve status

```
strix-serve status
```

Estado de los contenedores del stack; muestra también la URL del túnel activo
si `share` está en uso.

### strix-serve ps

```
strix-serve ps
```

Lista los modelos elegidos y su estado (instancias corriendo).

### strix-serve logs

```
strix-serve logs [gufo|halogen|litellm|webui|db|tunnel]
```

Logs de un componente; sin argumento, de todo.

### strix-serve metrics

```
strix-serve metrics
```

tok/s, uso de KV y drafter por instancia.

### strix-serve doctor

```
strix-serve doctor [--npu]
```

Comprobaciones del sistema: GPU, NPU (con `--npu`), memoria, memlock sin
límite, puerto, SELinux (`container_use_devices`), y si LiteLLM está enlazado
con el modelo del API. Sale con código 1 si hay `[error]`.

### strix-serve runtime

```
strix-serve runtime              # ver el motor de contenedores actual
strix-serve runtime podman|docker
```

Elige el motor de contenedores (por defecto `podman`; `docker` como
alternativa). Con Docker las Quadlet se traducen a `docker run` (el propio
Docker reintenta y guarda los registros); con Podman las llevan systemd.
Para cambiar:

- no puede haber servicios en marcha (`strix-serve down` antes);
- el destino debe responder (`podman ps` / `docker ps`);
- al pasar a Docker se borran las units de podman, y al revés los
  contenedores docker.

---

## Modelos

### strix-serve models

```
strix-serve models                 # lista (oficiales, propios y de halogen)
strix-serve models gufo            # solo gufo (omite la sección de halogen)
strix-serve models halogen         # solo checkpoints de halogen
strix-serve models --registry      # incluye extensiones (flag de gufo)
```

Bajo el capó ejecuta `gufo model list [args...]` dentro del contenedor y
añade la lista de modelos propios y de halogen. Cualquier argumento extra se
pasa a `gufo model list`.

### strix-serve install

```
strix-serve install [--gufo|--halogen] <id>
```

Descarga un modelo de gufo o prepara uno de halogen. IDs típicos:
`qwen27-q4`, `qwen27-q8`, `qwen4-35b-a3b-q4`, `qwen4-35b-a3b-q8`, etc.

Bajo el capó ejecuta `gufo model install <id>` en el contenedor: gufo baja el
repo de Hugging Face que ofrezca la extension del modelo, **fijando la
revision que la propia extension pin-a** (con verificacion SHA-256), y lo
registra en `installed.json`.

### strix-serve install hf (repos de Hugging Face con revision fijada)

```
strix-serve install hf <OWNER>/<NAME> [--revision <rev>] [--as <id>]
                       [--draft <OWNER>/<NAME>] [--draft-revision <rev>]
```

Baja un repo de Hugging Face **sin pasar por el registro de gufo**, con el
CLI `hf` del host (o `huggingface-cli`; usa el token de `hf auth login` para
modelos gated). Es el camino para modelos que ofrece una extension cuyo repo
conviene fijar a una revision concreta (p. ej. **Muse-Glimmer**).

| Opción | Efecto |
|---|---|
| `--revision <rev>` | fija la revision del repo principal (commit de HF) |
| `--as <id>` | id local; por defecto el nombre del repo (lo que hay tras la `/`) |
| `--draft <OWNER>/<NAME>` | baja ademas el drafter DFlash2 en `models/<id>/assistant/` |
| `--draft-revision <rev>` | fija la revision del drafter (solo con `--draft`) |

Destino: `~/.strix-serve/engines/gufo/models/<id>/`. Con `--draft`, si no
existe aún, escribe el sidecar `models/<id>/strix-serve.args` con:

```
--speculative dflash2 --dflash-model /models/<id>/assistant
```

para que `up` sirva el modelo con decodificacion especulativa.

**Ejemplo real (Muse-Glimmer 1.5 30B, extension `muse_glimmer` ya instalada):**

```bash
strix-serve install hf meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  --draft meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --draft-revision 1966a87abdb368b106ae19d1382667ecf6d0b928

strix-serve use Muse-Glimmer-1.5-30B-INT4   # o: strix-serve up <id>
```

Equivale a lo que se haria a mano:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --revision a40eef... --local-dir muse/INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --revision 1966a8... --local-dir muse/assistant
gufo serve llm --model muse/INT4 --speculative dflash2 --dflash-model muse/assistant
```

con `gufo serve` sustituido por `strix-serve up` (unidad persistente, GPU,
LiteLLM y todo lo demas ya cableados).

**Modelos safetensors**: si la carpeta del modelo no trae `.gguf` pero si
`model.safetensors.index.json` o `*.safetensors` (Meta INT4, embeddinggemma,
…y cualquier modelo que sondee una extension), `--model` apunta al
directorio entero (`/models/<id>`) y gufo lo sondea a traves de la
extension.

### Pasar parametros a gufo o halogen

Tres canales, segun el alcance:

1. **Puntual (cualquier comando de gufo)**: `strix-serve gufo <cmd> ...`
   pasa TODOS los argumentos tal cual al gufo del contenedor (con GPU y los
   directorios montados):

   ```bash
   strix-serve gufo serve llm --model /models/Muse-Glimmer-1.5-30B-INT4 \
     --speculative dflash2 --dflash-model /models/Muse-Glimmer-1.5-30B-INT4/assistant
   strix-serve gufo bench --model /models/qwen4-35b-a3b-q4/...
   strix-serve gufo model install meta-models/Muse-Glimmer-1.5-30B-INT4
   ```

   (Para un `serve` manual conviene parar antes el stack: `strix-serve down`,
   para no pelear por la GPU.)

2. **Persistente, por modelo (gufo serve)**: fichero
   `models/<id>/strix-serve.args` — una opcion por linea, `#` comentava. Se
   anade AL FINAL del comando `gufo serve` de la unidad, asi que tus valores
   mandan sobre lo que fija strix-serve:

   ```
   # models/Muse-Glimmer-1.5-30B-INT4/strix-serve.args
   --current-date 2026-12-25
   --cache-disk /models/.cache-disk
   ```

   Aplica a la instancia principal y a las instancias adicionales (`add`) de
   ese modelo. `install hf --draft` lo escribe automaticamente.

3. **Persistente, por motor (variables de entorno)**: `engines/gufo/config`
   u `engines/halogen/config`, lineas `KEY=VALUE` (`#` comentava). Se
   inyectan como `Environment=` en la unidad. Asi se pasan los parametros de
   **halogen** (que se configura por entorno: `HALOGEN_CTX`, etc.) y opciones
   de gufo como `NO_DRAFT=1` o `CACHE_RAM_BYTES=<n>`.

### strix-serve use

```
strix-serve use <id>
```

Cambia el modelo principal (solo gufo). Debe estar instalado.

### strix-serve rm

```
strix-serve rm <id>
```

Borra un modelo de gufo o un checkpoint de halogen del disco.

### strix-serve add

```
strix-serve add <id> [contexto]
strix-serve add <modalidad> <id>
```

Levanta otro modelo a la vez (instancia adicional) con contexto opcional
(`32k`, `128k`, `1m` o número de tokens).

Con modalidad levanta una instancia de gufo que **no es un LLM**: `asr`,
`tts`, `embedding`, `rerank`, `image`, `video`, `decision`,
`audio-generation`, `frame-postprocess`, `object-generation`. La unidad se
nombra `<id>-<modalidad>` y convive con el LLM principal (mismo modelo puede
estar repetido con modalidades distintas). Con `--dry-run` solo imprime la
unidad.

```bash
strix-serve add asr seamless-m4t-v2     # reconocimiento de voz
strix-serve add tts seamless-m4t-v2     # síntesis de voz
strix-serve add embedding embeddinggemma-300m
```

### strix-serve remove

```
strix-serve remove [modalidad] <id>
```

Detiene una instancia adicional (no borra el modelo; para eso es `rm`). Con
modalidad apunta a la instancia `<id>-<modalidad>`; sin ella, a la de LLM o a
la única que quede.

### Modelos propios

Un modelo que no viene de `gufo model install` se instala de dos formas:

- **Automática (repo de HF con revision)**: `strix-serve install hf <repo>`
  (ver arriba).
- **Manual**: copia el `.gguf` (o la carpeta safetensors completa) a:

```
~/.strix-serve/engines/gufo/models/<id>/<archivo>.gguf
~/.strix-serve/engines/gufo/models/<id>/          # safetensors: el directorio entero

# y úsalo con:
strix-serve use <id>
strix-serve add <id>
```

`strix-serve` busca en `models/<id>/` cualquier `.gguf` de pesos (excluye
`dflash` y `mmproj`; si hay partes divididas `-00001-of-`, usa la primera).
`mmproj` y `dflash2` se tratan por separado cuando el modo los necesita (se
cablean solos: `--mmproj` y `--speculative dflash2 --dflash-model`; para
quitar el drafter automatico, `NO_DRAFT=1` en `engines/gufo/config`). Si no
hay `.gguf` pero si hay `model.safetensors.index.json` o `*.safetensors`,
`--model` apunta al directorio y lo sondea la extension correspondiente. Si
hay **varios `.gguf` independientes** (modelos de varios ficheros, como
NeuTTS Mini: backbone + decoder + voice-encoder), `--model` apunta tambien a
la carpeta entera y la extension la sondea.

---

## Extensiones de gufo

### Dónde se instalan

- Directorio en el host: `~/.strix-serve/engines/gufo/extensions` (en el
  código, `EXTDIR`; se crea automáticamente).
- Dentro del contenedor de gufo se monta como `/extensions` y se expone con
  la variable de entorno `GUFO_EXTENSIONS_DIR=/extensions`.
- Los modelos se montan igual: `MODELS` → `/models` con
  `GUFO_MODELS_DIR=/models`.
- El directorio de extensiones lo ven tres cosas: el CLI (`strix-serve gufo
  extension …`), el servidor (`gufo serve`) y las units del stack (la
  quadlet incluye `Volume=<EXTDIR>:/extensions:z`).
- En `gufo-stack.c` (la variante del stack) la ruta se puede sobreescribir
  con la variable de entorno `GUFO_EXTENSIONS`; si no, usa
  `~/gufo/extensions` (o el `ROOT` configurado).

### strix-serve gufo

```
strix-serve gufo <comando> [args...]
```

Ejecuta **cualquier comando de gufo** dentro del contenedor con acceso a la
GPU. Es el puente para todo lo que el stack no expone directamente.

Qué hace por debajo (`cmd_gufo` en `strix-serve.c`):

1. Comprueba que halogen no esté corriendo (si lo está, se queda con la GPU y
   aborta: *"halogen esta corriendo y se queda con la GPU… Paralo con:
   strix-serve down"*).
2. Monta `podman run --rm` (con `-t` si hay terminal) con:
   - `--device /dev/kfd --device /dev/dri --group-add keep-groups`
   - `--ulimit memlock=-1:-1`
   - `--userns=keep-id:uid=1000,gid=1000`
   - `-e GUFO_MODELS_DIR=/models -e GUFO_EXTENSIONS_DIR=/extensions`
   - `-v <MODELS>:/models:z -v <EXTDIR>:/extensions:z`
3. Pasa todos los argumentos tal cual al binario `gufo` de la imagen
   `ghcr.io/gufo-org/toolboxes/gufo-runtime`.

Comandos de gufo que se usan por esta vía:

| Comando | Para qué |
|---|---|
| `gufo chat`, `gufo prompt` | interactivo (funciona con terminal) |
| `gufo diagnose` | diagnóstico del sistema |
| `gufo bench --model /models/<id>/<file>.gguf` | benchmark de un modelo |
| `gufo eval` | evaluación |
| `gufo transcribe` | transcripción (ASR) |
| `gufo speak` | síntesis de voz (TTS) |
| `gufo decide` | modelos de decisión |
| `gufo video` | generación de video |
| `gufo extension install/list/…` | gestión de extensiones (abajo) |
| `gufo model clean` | lista basura en `models/` (para borrar: `--delete`) |
| `gufo model list` | lista de modelos (también vía `strix-serve models`) |
| `gufo help` | ayuda de gufo |

Ejemplos:

```
strix-serve gufo diagnose
strix-serve gufo model clean                       # lista
strix-serve gufo model clean --delete              # borra
strix-serve gufo bench --model /models/qwen4-35b-a3b-q4/Qwen4-35B-A3B-Q4_K_M.gguf
```

Con Halogen corriendo está **bloqueado** (no hay GPU para un segundo
proceso). Con gufo también conviene parar el stack (`strix-serve down`) para
los benches.

### strix-serve gufo extension install

```
strix-serve gufo extension install <carpeta> [--yes]
```

Instala una extensión desde una **carpeta local**.

Cómo funciona el montaje de la carpeta (`cmd_gufo`, línea ~741):

- El contenedor **no ve el filesystem del host**, así que `strix-serve` hace
  `realpath()` de la carpeta pasada como argumento.
- Si es un directorio existente, lo monta adicionalmente dentro del
  contenedor: `-v <ruta-real>:/ext-src/<nombre>:z`.
- Reescribe el argumento para que gufo reciba la ruta **de dentro del
  contenedor** (`/ext-src/<nombre>`).
- Gufo copia/registra la extensión en `GUFO_EXTENSIONS_DIR` (`/extensions`),
  que es el `EXTDIR` del host. El registro queda en
  `~/.strix-serve/engines/gufo/extensions/installed.json`.
- `--yes` es el flag de gufo para no pedir confirmación.

### strix-serve gufo extension list

```
strix-serve gufo extension list
```

Lista las extensiones instaladas (lee el registro en el directorio montado).

### Flujo completo de instalación

Las extensiones de Gufo (SeamlessM4T v2, SeamlessExpressive) y el conversor a
GGUF viven en su propio repositorio:
[EroPerez/gufo-extensions](https://github.com/EroPerez/gufo-extensions).

```bash
# 1. (opcional) parar el stack; obligatorio si halogen está corriendo
strix-serve down

# 2. clonar el repo de extensiones
git clone https://github.com/EroPerez/gufo-extensions

# 3. instalar desde su carpeta (ruta relativa o absoluta; se resuelve con realpath)
strix-serve gufo extension install gufo-extensions/extensions/seamless_m4t_v2 --yes

# 4. verificar
strix-serve gufo extension list

# 5. reiniciar el stack para que el servidor cargue la extensión
strix-serve up
```

Tras instalar, la extensión queda en `~/.strix-serve/engines/gufo/extensions`
y **hay que reiniciar** (`strix-serve up`) para que `gufo serve` la cargue.

### installed.json

Registro de extensiones instaladas en
`~/.strix-serve/engines/gufo/extensions/installed.json`. Esquema real
(versión actual del sistema):

```json
{
  "schema": 1,
  "extensions": [
    {
      "name": "seamless_m4t_v2",
      "version": "0.1.0",
      "source": {
        "kind": "path",
        "location": "/ext-src/seamless_m4t_v2",
        "revision": ""
      },
      "digest": "0e37fcc8…",
      "replace_builtin": false
    },
    {
      "name": "muse_glimmer",
      "version": "0.6.1",
      "source": {
        "kind": "registry",
        "location": "https://github.com/franzmoca/muse-glimmer-gufo-extension",
        "revision": "d1308114…"
      },
      "digest": "c25476d1…",
      "replace_builtin": false
    }
  ]
}
```

Campos:

| Campo | Significado |
|---|---|
| `schema` | versión del esquema del registro |
| `name`, `version` | nombre y versión de la extensión |
| `source.kind` | `path` = instalada desde carpeta local (montada en `/ext-src/…`); `registry` = descargada de una URL (repo git) con `revision` fijada |
| `source.location` | ruta de origen o URL del repo |
| `source.revision` | commit fijado (solo `registry`) |
| `digest` | hash de contenido del paquete instalado |
| `replace_builtin` | si sustituye a una extensión integrada |

---

## Crear una extensión nueva

### create-gufo-extension.sh (en EroPerez/gufo-extensions)

El script que automatiza la creación del esqueleto de una extensión ya no
vive en este repo: está en
[EroPerez/gufo-extensions](https://github.com/EroPerez/gufo-extensions)
(`tools/create-gufo-extension.sh`). Clónalo y úsalo desde ahí:

```bash
git clone https://github.com/EroPerez/gufo-extensions
./gufo-extensions/tools/create-gufo-extension.sh <nombre-extension> [opciones]
```

**Opciones:**

| Opción | Descripción | Default |
|---|---|---|
| `--version VERSION` | versión inicial de la extensión | `0.1.0` |
| `--api-version VERSION` | versión mínima de la API de Gufo | `>= 0.1.12` |
| `--author AUTHOR` | autor/maintainer | (vacío) |
| `--license LICENSE` | licencia | `MIT` |
| `--capability CAP` | capacidad; **se puede repetir** varias veces | `text` si no se pone ninguna |
| `--model-id ID` | ID del modelo(s) a soportar; se puede repetir | nombre de la extensión |
| `--gufo-dir DIR` | checkout de Gufo (para copiar su template) | se busca en `../gufo`, `../../gufo` |
| `--output DIR` | directorio de salida | `./extensions` |
| `-h`, `--help` | ayuda | — |

**Capacidades disponibles:**

| Capacidad | Significado | Librería CMake |
|---|---|---|
| `text` | generación de texto (chat, completions) | `gufo::text` |
| `image` | generación y edición de imágenes | `gufo::image` |
| `audio` | ASR (reconocimiento) y TTS (síntesis) | `gufo::asr`, `gufo::tts` |
| `video` | generación de video | `gufo::video` |
| `decision` | modelos de decisión | `gufo::decision` |
| `rerank` | reranking de documentos | `gufo::rerank` |
| `embedding` | embeddings de texto | `gufo::embeddings` |

**Comportamiento:**

- Normaliza el nombre a `snake_case` (nombre interno) y `CamelCase` (clases).
- Crea `<output>/<nombre_snake>/` y falla si ya existe.
- Si encuentra `examples/extension_template` en el checkout de Gufo
  (`--gufo-dir` o rutas relativas), **copia el template**.
- Si no, genera la estructura básica mínima (ver abajo).
- Genera `README.md` y `.gitignore`, e inicializa un repo git con el
  commit inicial.

**Ejemplo:**

```bash
./gufo-extensions/tools/create-gufo-extension.sh mi-modelo-imagen \
  --author "Mi Nombre" \
  --capability image \
  --model-id mi-modelo-v1
```

### Estructura generada

```
mi_modelo_imagen/
├── extension.json                  # manifest de la extensión
├── extension.cmake                 # target CMake (gufo_extension_target)
├── src/
│   └── mi_modelo_imagen_model.cpp  # código: probe, factory y register_*()
├── tests/
│   └── test_mi_modelo_imagen.cpp   # tests (gtest)
├── README.md                       # documentación generada
└── .gitignore
```

**`extension.json`** (manifest) — campos del generador:

```json
{
  "name": "mi_modelo_imagen",
  "version": "0.1.0",
  "api_version": ">= 0.1.12",
  "registration_target": "gufo_mi_modelo_imagen",
  "entry": "register_mi_modelo_imagen",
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
```

**`src/*.cpp`** — la extensión implementa:

1. `probe_<nombre>(path)`: función que verifica si los archivos del modelo
   son válidos.
2. `create_<nombre>(config)`: factory que crea la instancia del modelo.
3. `register_<nombre>(Registry&)`: registra los providers según capacidades
   (`register_text_provider`, `register_image_provider`,
   `register_asr_provider`, `register_tts_provider`,
   `register_video_provider`, `register_decision_provider`,
   `register_rerank_provider`, `register_embedding_provider`).
4. Entry point `extern "C" register_<nombre>(gufo::ext::Registry&)` que
   coincide con el campo `entry` del manifest.

El `extension.cmake` define el target con `gufo_extension_target(NAME …
SOURCES … LINK_LIBRARIES gufo_ext_runtime)` y enlaza las librerías según las
capacidades elegidas.

### Compilar y probar

```bash
# con Gufo en el árbol (desde el checkout de gufo):
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=$(pwd)
cmake --build --preset gpu-test --target gufo <snake>_tests --parallel 4
ctest --preset gpu-full -R '^<snake>\.' --output-on-failure
```

Pasos sugeridos al final del script:

1. `cd <dir-creado>`
2. editar `src/<snake>_model.cpp`
3. implementar probe y factory
4. registrar providers en `register_<snake>()`
5. agregar tests en `tests/test_<snake>.cpp`
6. compilar con `cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=$(pwd)`

### Instalar la extensión creada

Desde la carpeta de la extensión (o su padre), vía el contenedor:

```bash
strix-serve gufo extension install <ruta-a-la-carpeta> --yes
strix-serve gufo extension list
strix-serve up          # reiniciar para que el servidor la cargue
```

---

## Componentes del stack

### strix-serve component

```
strix-serve component <nombre> <on|off>
strix-serve components              # ver estado (alias: component sin args)
```

Componentes opcionales del stack:

| Componente | Qué es |
|---|---|
| `litellm` | proxy de API (puerto 4000) |
| `webui` | Open WebUI (el chat) |
| `db` | base de datos |
| `tunnel` | túnel Cloudflare |

Nota: encender `webui` requiere que `litellm` esté encendido (se
comprueba y se encadenan).

### strix-serve chat

```
strix-serve chat on|off
```

Enciende/apaga el chat (Open WebUI). Equivale a `component webui on|off`.

### strix-serve lan

```
strix-serve lan on|off
```

Publica la API en la red local o solo en localhost.

### strix-serve keys

```
strix-serve keys
```

Muestra el usuario y las claves de LiteLLM.

---

## Perfiles

### strix-serve profiles

```
strix-serve profiles list           # listar perfiles (también: profiles sin args)
strix-serve profiles add            # crear un perfil (nombre motor modelo …)
strix-serve profiles rm <nombre>    # borrar un perfil
```

Un perfil guarda una configuración de arranque completa (motor, modelo,
opciones) para usarla con `strix-serve switch <perfil>` o `up --profile <n>`.

---

## Publicación

### strix-serve share

```
strix-serve share          # publica el API
strix-serve share api      # publica el API (forma explícita)
```

Publica mediante Cloudflare (contenedor `stack-tunnel`). La URL resultante
aparece en `strix-serve status`.

### strix-serve unshare

```
strix-serve unshare
```

Corta la publicación (`podman rm -f stack-tunnel`).

---

## Arranque automático y versión

### strix-serve autostart

```
strix-serve autostart on|off
```

Arranca el stack al iniciar sesión (crea/borra la sección `[Install]
WantedBy=default.target` de las units y el fichero `state/autostart`).

### strix-serve version

```
strix-serve version        # alias: --version, -V
```

Muestra la versión del binario.

### strix-serve update

```
strix-serve update [--no-restart]
```

Descarga la última imagen de Gufo, recompila las extensiones instaladas y
reinicia sus instancias. Con `--no-restart` deja el reinicio para luego.

---

## Variables de entorno

| Variable | Dónde | Efecto |
|---|---|---|
| `STRIX_SERVE_HOME` | strix-serve | raíz de datos (default `~/.strix-serve`) |
| `STRIX_SERVE_DIR` | strix-serve | nombre anterior de la anterior; se respeta si la primera no está |
| `GUFO_MODELS` | strix-serve | sobreescribe el directorio de modelos (`engines/gufo/models`) |
| `GUFO_EXTENSIONS` | gufo-stack.c | sobreescribe el directorio de extensiones (default `<ROOT>/gufo/extensions`) |
| `GUFO_MODELS_DIR` | dentro del contenedor | `/models` (lo fija strix-serve en cada ejecución del contenedor) |
| `GUFO_EXTENSIONS_DIR` | dentro del contenedor | `/extensions` (lo fija strix-serve en cada ejecución del contenedor) |

---

## Notas y restricciones

- **GPU compartida**: gufo y halogen no pueden correr a la vez. Los comandos
  `up`/`gufo` lo comprueban y piden liberar la GPU (`--force`/`--yes` para no
  preguntar; sin terminal, `--force` es obligatorio).
- **Instalar extensión con halogen arriba**: bloqueado; `strix-serve down`
  primero.
- **Benches**: conviene parar el stack (`strix-serve down`) antes.
- **El contenedor no ve el host**: por eso `extension install` monta la
  carpeta en `/ext-src/<nombre>` y reescribe la ruta del argumento.
- **Reinicio tras instalar**: la extensión la carga el servidor al arrancar;
  usa `strix-serve up` (o `down` + `up`) tras instalar.
- **SELinux**: los montajes usan `:z`; si los dispositivos están bloqueados,
  `sudo setsebool -P container_use_devices true` (lo detecta `doctor`).
- **Binario Cosmopolitan**: el mismo `strix-serve` corre en Linux, Windows y
  macOS (build-once, run-anywhere). Fuente: `strix-serve.c`; compilar con
  `cosmocc`.
- **`gufo-stack.c`** es una variante del mismo flujo con diferencias
  menores (p. ej. `GUFO_EXTENSIONS` para la ruta de extensiones).
- **Completación zsh**: `completion.zsh` ofrece los comandos, subcomandos de
  `gufo` (incluido `extension`), modelos instalados y `--registry`.