# strix-serve

[English](README.en.md)

El stack local de IA en **un solo archivo**: motor de inferencia (Gufo o
Halogen) → LiteLLM (API y claves) → Open WebUI (chat), con red local y
Cloudflare para compartir. Funciona con Podman rootless (servicios Quadlet de
tu usuario) en un PC con AMD Strix Halo. `strix-serve.exe` es un solo archivo
con [Cosmopolitan](https://github.com/jart/cosmopolitan): genera la
configuración y controla todo.

> Sustituye a [`gufo-stack`](#gufo-stack-el-original): mismos comandos, mismo
> estado y mismas units, con dos motores y piezas opcionales.

## Instalar

Desde la carpeta del repo:

    ./install.sh              # instala en ~/.strix-serve

Opciones: `--home DIR` (otro destino), `--no-start` (no relanzar el stack al
terminar), `--no-shell` (no tocar `~/.zshrc`) y `--yes` (no preguntar).

Qué hace:

1. copia el binario a `~/.strix-serve/bin/strix-serve` (si no hay binario, lo
   compila con `cosmocc` usando `make release`; si tampoco está `cosmocc`,
   descarga `strix-serve.exe` de la última release de GitHub);
2. crea el árbol de directorios;
3. **mueve** los modelos que hubiera (`~/gufo/models`, `~/halogen-models`) a la
   carpeta de cada motor —se mueven, no se enlazan: podman no sigue enlaces
   simbólicos en los orígenes de los volúmenes—;
4. copia el estado y los secretos a `state/`;
5. crea la configuración de cada motor si no existe;
6. añade el alias y el autocompletado a `~/.zshrc`;
7. si el stack estaba corriendo, lo para, lo vuelve a levantar con las rutas
   nuevas y pasa el `doctor`.

Puedes reejecutarlo cuando quieras: lo que ya está en su sitio no se pisa.

### Compilar y ejecutar

Los binarios (`strix-serve.exe` y `gufo-stack.exe`) no se guardan en el repo:
se generan con `make` o se descargan de
[GitHub Releases](https://github.com/EroPerez/strix-serve/releases). Para
compilarlos hace falta la toolchain de
[Cosmopolitan](https://github.com/jart/cosmopolitan) (`cosmocc`) en el `PATH`
(en este PC está en `~/.local/opt/cosmocc/bin`):

    make release          # compila strix-serve.exe y gufo-stack.exe con -O2
    make run              # ejecuta ./strix-serve.exe
    make run ARGS="up"    # le pasa argumentos
    make clean            # borra los binarios y los ficheros de depuracion
    strix-serve version   # version embebida (tambien --version o -V)

`make release` embebe `git describe --tags --always --dirty` en el binario; la
release de GitHub usa el nombre del tag (`v1.3.0`). `strix-serve version` no
crea directorios ni consulta la red.

Al subir un tag `v*`, `.github/workflows/release.yml` compila ambos CLI con
`cosmocc 5.1.0` y adjunta `strix-serve.exe` y `gufo-stack.exe` a la release de
ese tag.

### Dónde vive cada cosa

    ~/.strix-serve/
    ├── bin/strix-serve          el binario
    ├── bin/completion.zsh       autocompletado de zsh
    ├── state/                   estado y secretos del stack
    │   ├── .env  litellm.yaml  db.env  litellm.env  webui.env
    │   └── model  extra  contexts  chat  lan  autostart
    │       engine  port  npu  served  halo-model  components  profiles
    └── engines/
        ├── gufo/
        │   ├── models/          los GGUF
        │   └── config           KEY=VALUE, se inyecta al contenedor
        └── halogen/
            ├── models/          los .hgn
            └── config           KEY=VALUE (HALOGEN_CTX, HALOGEN_API_KEY…)

`STRIX_SERVE_HOME` cambia la carpeta de instalación (por defecto
`~/.strix-serve`).

La **configuración de cada motor** son líneas `KEY=VALUE` (una por línea, `#`
para comentarios) que strix-serve pasa al contenedor al levantarlo. Van después
de lo que fija la propia herramienta, así que mandan ellas:

    # ~/.strix-serve/engines/halogen/config
    HALOGEN_CTX=262144
    HALOGEN_KV_POOL_POSITIONS=524288

## Podman o Docker

strix-serve usa Podman (rootless, con servicios Quadlet). También funciona con
Docker:

    strix-serve runtime            # el motor en uso
    strix-serve runtime docker     # cambiar (antes: strix-serve down)

Sin elegir nada usa Podman, o Docker si es el único instalado. La variable
`STRIX_SERVE_RUNTIME` manda sobre lo elegido. Tu usuario debe poder usar Docker
(grupo `docker`).

Con Docker no hay systemd de usuario: strix-serve traduce las mismas unidades
(en `state/units/`) a `docker run`, y Docker reinicia los contenedores que caen.
Diferencias:

- `autostart on` necesita que Docker arranque con el equipo
  (`sudo systemctl enable docker`), y solo recupera lo que estaba en marcha:
  tras `down` hace falta `up`.
- Con `lan on`, Docker abre los puertos aunque el cortafuegos los bloquee.
- Las imágenes y los volúmenes (usuarios de Open WebUI, claves de LiteLLM) son
  de cada motor: al cambiar no se trasladan. Los modelos sí se comparten.
- Docker rootless no está probado.

## Direcciones

| Qué | Dónde |
|---|---|
| Chat | http://127.0.0.1:3000 |
| Panel de LiteLLM | http://127.0.0.1:4000/ui |
| API con claves (LiteLLM) | http://127.0.0.1:4000/v1 |
| Modelo principal, sin clave | http://127.0.0.1:8080/v1 |
| Modelos adicionales (solo Gufo), sin clave | puertos 8081, 8082… |

`127.0.0.1` es la dirección de este PC. Por defecto los mismos puertos escuchan
también en la red local (ver [Compartir en la red local](#compartir-en-la-red-local)).

## Cómo se eligen los puertos

Los asigna el stack, no hay que indicarlos:

| Puerto | Quién lo usa |
|---|---|
| 3000 | chat (fijo) |
| 4000 | LiteLLM (fijo) |
| 8080 | modelo principal: el **primero** que eliges en `up`, el de `use` o el que fijes con `--port` |
| 8081, 8082… | los demás modelos de Gufo, en el **orden** en que los eliges en `up` o los añades con `add` |

Ejemplo: `strix-serve up qwen27-q4 qwen4-35b-a3b-q4` deja Qwen3.8 en 8080 y
Qwen4 en 8081. Al quitar una instancia, las siguientes bajan de puerto. No se
comprueba si el puerto está ocupado por otro programa, salvo en `add`, que se
niega antes de tocar nada (`strix-serve doctor` mira el principal). `strix-serve ps` muestra la asignación actual.

A través de LiteLLM (4000) no importa el puerto: se pide el modelo por nombre
(`gufo/<id>` o el que reporte Halogen).

Para cambiar el puerto del motor principal: `strix-serve up --port 8081`.

## Alias y autocompletado (zsh)

`install.sh` ya lo deja configurado. A mano, en `~/.zshrc`:

    alias strix-serve="$HOME/.strix-serve/bin/strix-serve"
    source "$HOME/.strix-serve/bin/completion.zsh"

Abre una terminal zsh nueva (o ejecuta `source ~/.zshrc` estando en zsh).
Entonces `strix-serve <Tab>` propone los comandos, y `strix-serve use <Tab>`,
`add`, `remove`, `logs`… proponen los modelos; las opciones de `up`
(`--halogen`, `--npu`, `--port`, `--profile`…) también salen.

## Empezar

    strix-serve doctor       # comprueba la máquina antes de nada
    strix-serve up           # levanta el motor y modelo de la última vez
    strix-serve status       # qué está corriendo
    strix-serve down         # detener todo (los datos se conservan)

`up` sin argumentos usa el motor activo: con Halogen repite su último modelo y
con Gufo abre el menú de modelos. `up gufo` y `up halogen` cambian de motor y
recuperan sin menú el último modelo de ese motor:

    strix-serve up                        # menú interactivo
    strix-serve up all                    # todos, sin preguntar
    strix-serve up gufo                   # Gufo con su último modelo
    strix-serve up halogen                # Halogen con su último modelo
    strix-serve up qwen4-35b-a3b-q4 qwen27-q4   # esos; el primero es el principal

En el menú, escribe los números separados por espacio (el primero es el
principal), `a` para todos o Enter para cancelar. Los que no elijas se detienen.
Si no hay ningún modelo instalado, te indica cómo descargar uno. El menú
también pregunta si levanta el chat (Open WebUI); la respuesta queda guardada
(archivo `chat`) y los `up` sin menú la respetan. Para cambiarla sin abrir el
menú: `strix-serve chat on|off` (o `--chat`/`--no-chat` en cada `up`). La
respuesta queda guardada en `state/chat`.

La primera cuenta que se crea en el chat es la administradora. El usuario y las
claves de LiteLLM se ven con `strix-serve keys`.

Tras reiniciar el PC hay que ejecutar `strix-serve up`, salvo que actives
`strix-serve autostart on` (arranca al iniciar sesión).

## Los dos motores

| Motor | Imagen | Pesos | Notas |
|---|---|---|---|
| `gufo` | `ghcr.io/gufo-org/toolboxes/gufo-runtime:latest` | `.gguf` en `~/.strix-serve/engines/gufo/models` | el de siempre; admite varias instancias |
| `halogen` | `ghcr.io/peonist-ai/halogen-flash-server:0.23.9` | `.hgn` en `~/.strix-serve/engines/halogen/models` | Qwen3.8-Flash-Next y derivados; **un solo proceso** |

El motor activo se guarda en `state/engine`. `up` sin modelo repite el que
hubiera; `up <modelo>` vuelve a Gufo.

### Cambiar de motor

    strix-serve up gufo                     # último modelo de Gufo
    strix-serve up gufo qwen27-q4           # Gufo con otro modelo
    strix-serve up halogen                  # último modelo de Halogen
    strix-serve up halogen <repo_o_hgn>     # igual que up --halogen <repo_o_hgn>

`up gufo` recupera el modelo principal y las instancias extra que sigan
registradas. Al pasar a Halogen las extras se descartan, así que a la vuelta
solo se recupera el principal. Si ese modelo ya no está instalado, abre el
menú. `up --gufo`, sin modelo, abre siempre el menú.

### Gufo

Sirve GGUF y admite varias instancias a la vez (una por modelo, en puertos
distintos). Es el motor de `gufo-stack`: los modelos se instalan con
`strix-serve install` y se ven con `strix-serve models`.

### Halogen

Imagen cerrada de peonist-ai con kernels escritos para gfx1151. El modelo es un
repo de Hugging Face (se descarga en el primer arranque) o un `.hgn` que ya
tengas en `~/.strix-serve/engines/halogen/models`:

    strix-serve up --halogen                                   # Flash-Next (descarga ~118 GiB)
    strix-serve up --halogen qwen38-27b-ht4.hgn                # checkpoint local
    strix-serve up --halogen peonist-ai/halogen-qwen4-35b-a3b-ht4
    strix-serve up --halogen --npu                             # + modelos pequeños en la NPU

- La primera vez tarda: descarga la imagen y los pesos, y luego los carga en
  memoria (~68 GiB fijados en el caso de Flash-Next).
- `up` muestra el tiempo de espera y el tamaño total de la carpeta de modelos, e
  informa si el servicio falla. `strix-serve logs halogen` sigue el diario del
  servicio, con el avance de la descarga.
- La caché de Hugging Face va en `models/.cache/huggingface` (`HF_HOME`).
- Halogen escucha en 8731 dentro del contenedor y se publica en el puerto del
  stack (8080), así que LiteLLM y el chat no se enteran del cambio.
- El nombre con que aparece en la API es el que reporta el propio servidor
  (`halogen-qwen3.8-flash-next`); `up` lo lee de `/v1/models` y se lo pasa a
  LiteLLM.
- Con `--npu` sirve además modelos pequeños en la NPU XDNA (`decider-0.8b`,
  embeddings, reranker, guardia…) detrás del mismo puerto. Exige el reloj de
  fábrica sostenido (unidad `halogen-fabric-clock` del repo de Halogen);
  `strix-serve doctor --npu` lo comprueba.
- El modelo también se prepara desde la CLI: `strix-serve install --halogen <repo_o_hgn>`
  copia un checkpoint a `~/.strix-serve/engines/halogen/models` (o lo registra) y `rm` lo borra; con
  un repo, los pesos los descarga el propio servidor en el primer arranque.
- `use`, `add` y las instancias adicionales **no existen** con Halogen.

#### Memoria

Halogen necesita RAM del sistema aunque sobre VRAM reservada a la GPU. Con 96 GB
asignados a la GPU quedaban unos 31 GB para el sistema, y
`halogen-qwen4-35b-a3b-ht4` no llegó a cargar:
`checkpoint: refusing to pin`. Con la configuración actual (1 GB en BIOS y
100 GiB de GTT, ver [Memoria de la GPU](#memoria-de-la-gpu-ttmgtt)) hay unos
124 GB visibles. Opciones:

- Reservar menos VRAM en la BIOS o aplicar la configuración de
  [Memoria de la GPU](#memoria-de-la-gpu-ttmgtt).
- Pedir menos memoria en `~/.strix-serve/engines/halogen/config`:

      HALOGEN_MAX_TOK=16384
      HALOGEN_KV_POOL_POSITIONS=262144

  El pool no puede ser menor que un contexto. Puede que estos dos ajustes solos
  no basten; el diario indica cuánto falta.
- Parar otros programas que ocupen RAM.

El tamaño del checkpoint y la VRAM reservada no bastan para saber si puede
arrancar: Halogen también exige RAM disponible para fijar páginas y conservar
su margen de seguridad. `doctor` muestra una estimación, no una garantía.
Tras cambiar la BIOS, comprueba los valores efectivos de RAM, VRAM y GTT antes
de aumentar contexto o pool.

### Un solo motor a la vez

Con Halogen no se puede levantar más de un proceso a la vez: el servidor se
queda con la GPU y la memoria unificada (los pesos de Flash-Next ocupan ~68
GiB fijados en RAM), así que no hay instancia adicional ni segundo motor.
`add` lo impide, `up --halogen` suelta las instancias de Gufo que hubiera y
`strix-serve gufo <comando>` también se niega si Halogen está corriendo. Si
quieres varios modelos a la vez, usa Gufo.

Con Gufo también hay un límite físico: Qwen4 35B + Qwen3.8 27B usan unos 69 de
96 GB recién cargados, y crece con conversaciones largas. Un tercero tendría que
ser pequeño. Con varias instancias, la caché en RAM de cada una se limita a
4 GB (variable `CACHE_RAM_BYTES`).
El generador lee `CACHE_RAM_BYTES` y `NO_DRAFT` de
`engines/gufo/config`; una variable no vacía del entorno de la CLI prevalece
para generar los argumentos. `NO_DRAFT` desactiva el draft con cualquier valor
no vacío, incluido `0`. La limitación de caché solo se aplica con varias
instancias. Las variables del archivo se inyectan también en el contenedor.

`up` gestiona los conflictos solo: detecta quién tiene la GPU (también un
`gufo-stack` levantado a mano), lo para y arranca el motor pedido. Si otro
proceso tiene abierto `/dev/kfd`, lo lista y pregunta; sin terminal hace falta
`--force`.

### Qué comandos valen con cada motor

| Comando | Gufo | Halogen |
|---|---|---|
| `up`, `down`, `status`, `ps`, `logs`, `doctor`, `metrics` | sí | sí |
| `models` | sí (registro + modelos propios) | sí (checkpoints `.hgn`) |
| `install <id>` | descarga del registro de gufo | copia el `.hgn` o registra el repo |
| `rm <id>` | borra un modelo de gufo | borra el checkpoint de halogen |
| `use <id>` | sí | no (hay un solo modelo: `up --halogen`) |
| `add` / `remove` (instancias extra) | sí | no |
| `gufo <comando>` | sí | no (se niega con halogen corriendo) |
| `component`, `chat`, `lan`, `share`, `unshare`, `keys`, `autostart` | sí | sí (son del stack, no del motor) |
| `profiles` | sí | sí (cada perfil guarda su motor) |

`install` y `rm` usan el motor activo; con `install --gufo` / `--halogen` se fuerza:

    strix-serve install --halogen qwen38-27b-ht4.hgn   # copia a ~/.strix-serve/engines/halogen/models
    strix-serve install --halogen peonist-ai/halogen-qwen3.8-flash-next
    strix-serve rm qwen38-27b-ht4.hgn

## Componentes opcionales

Además del motor, el stack son cuatro piezas; cualquiera se apaga:

    strix-serve component             # estado de las cuatro
    strix-serve component webui off   # sin chat
    strix-serve component litellm off
    strix-serve component db off      # LiteLLM arranca sin claves guardadas
    strix-serve component tunnel off  # sin Cloudflare

Apagar `litellm` desactiva también el chat (no tiene adónde apuntar). Lo que se
apaga deja de escribirse como unit, así que no arranca con `autostart`.

`status` muestra la URL pública del túnel rápido activo leyendo sus registros.
Solo acepta dominios `trycloudflare.com`, no ejecuta los registros ni espera a
que aparezca una URL nueva. Con un túnel con nombre administrado en Cloudflare,
la URL depende de la configuración del panel y puede no aparecer aquí. Si el
túnel está encendido pero aún no hay URL disponible, lo indica sin fallar.

## Perfiles

Preajustes de arranque (motor, modelo, contexto, NPU y puerto):

    strix-serve profiles add rapido gufo qwen4-35b-a3b-q4 32768
    strix-serve profiles add flash halogen peonist-ai/halogen-qwen3.8-flash-next 262144
    strix-serve profiles add flash-npu halogen peonist-ai/halogen-qwen3.8-flash-next 131072 1
    strix-serve profiles              # listar
    strix-serve profiles rm rapido
    strix-serve up --profile rapido

Cada línea de `state/profiles`: `nombre motor modelo ctx npu puerto`, con `-`
para lo que no lleve. Las opciones de la CLI manda sobre el perfil.

## doctor

    strix-serve doctor          # motor activo
    strix-serve doctor --npu    # como si fuera a usar la NPU

Comprueba sin levantar nada: `/dev/kfd` y permisos, grupos `render`/`video`,
nodos de render, GTT y carve-out de VRAM, límite TTM, RAM disponible y si el
modelo cabe, NPU (`accel0`, `amdxdna`, IOMMU, reloj de fábrica), podman,
puerto, SELinux (`container_use_devices`), `memlock` y el enlace con LiteLLM.
Sale con 1 si hay algún `[error]`.

## Modelos

    strix-serve models              # listar (--registry incluye extensiones)
    strix-serve models halogen      # solo los checkpoints .hgn de halogen
    strix-serve install <id>        # descargar (gufo) / preparar (halogen)
    strix-serve use <id>            # cambiar el modelo principal (solo Gufo)
    strix-serve rm <id>             # borrar del disco (modelo o checkpoint)

Con Halogen activo (o con `--halogen`), `install` copia el checkpoint a
`~/.strix-serve/engines/halogen/models` y lo deja elegido; si es un repo de Hugging Face solo lo
registra, porque los pesos los descarga el servidor en el primer `up`.

En LiteLLM y en el chat cada modelo de Gufo se llama `gufo/<id>`, por ejemplo
`gufo/qwen27-q4`; `up` los registra y lo confirma. El chat se conecta solo a
LiteLLM. El acceso directo al modelo principal (puerto 8080) también acepta
`local`, que es lo que usa OpenCode. `use` y `add <id>` son para **modelos de
texto**; los demás (voz, imagen, embeddings…) llevan su modalidad:
`add <modalidad> <id>` o `up --<modalidad> <id>` (ver
[Otras modalidades de Gufo](#otras-modalidades-de-gufo)).

Orientación para 96 GB de memoria de GPU:

| Modelo | Descarga | Nota |
|---|---|---|
| `qwen4-35b-a3b-q4` | 37 GB | probado |
| `qwen27-q4` | 20 GB | probado |
| `qwen27-q8`, `qwen4-35b-a3b-q8`, `inkling-2-mini` | 34, 63, 19 GB | sin probar |
| `flash-next-q4`, `deepseek41`, `minimax-h3` | más de 100 GB | no caben enteros en la GPU |

Para Qwen3.8-Flash-Next y derivados (`.hgn`) está Halogen, no Gufo.

### Modelos propios (no vienen de `strix-serve install`)

Cualquier GGUF se puede usar aunque Gufo no lo registre: créate una carpeta en
`~/.strix-serve/engines/gufo/models/<id>/`, copia ahí el `.gguf` de pesos (si viene dividido en
varias partes, cópialas todas; sin dflash ni mmproj) y usa `strix-serve use <id>`
o `strix-serve add <id>` como con cualquier otro. `strix-serve models` los lista
aparte y `strix-serve rm <id>` borra la carpeta.

Instalado así (de [Rumiii/Qwen4-35B-A3B-Fable-5-Coder-GGUF](https://huggingface.co/Rumiii/Qwen4-35B-A3B-Fable-5-Coder-GGUF), finetune de Qwen4-35B-A3B para código y tool-calling, solo texto):

Probadas y **borradas** (no cargan en Gufo): `fable5-coder-q4` (Q4_K_M,
34 GiB — `token_embd` en Q4_K y `per_layer` en Q5_0, tipos que el loader
rechaza) y `fable5-coder-q6` (Q6_K, 48 GiB — el loader exige F32/BF16/Q8_0 en
los tensores SSM del GDN y esa cuantización los trae en Q6_K). Ambas sirven
para llama.cpp/Ollama.

De las 17 cuantizaciones del repo, la **única compatible con Gufo es Q8_0**
(60 GB): mantiene los SSM en F32/Q8_0 y el resto en Q8_0 (aceptado en
expertos, mixers y densos). Necesita el mismo parche de cabecera 4D
(`tools/gguf_fix_dims.py`) y unos 62 GB de GPU, así que va como modelo
principal con contexto ≤256k, no junto al actual. Comparte el drafter DFlash2
de `qwen4-35b-a3b-q4` (enlace simbólico).

<details>
<summary>El parche de cabecera 4D</summary>

El cargador de Gufo (`qwen4exp_model`) exige `ndim==2` en `token_embd.weight`
y tipos concretos por tensor (estilo Unsloth). Todos los GGUF de ese repo
salen con los 912 tensores en 4D (`cols, rows, 1, 1`). Para `fable5-coder-q6`
se parcheo solo la cabecera (quitar los unos finales y desplazar los offsets;
los datos no se tocan) con `tools/gguf_fix_dims.py`; la cabecera original
queda en `*.gguf.hdr.bak` de cada parte. El parche funciona (el loader pasa
la validación de forma y llega a los tipos), pero Q6_K muere después en los
tensores SSM.

Uso (un fichero por invocación; en un GGUF dividido, una vez por parte):

    # 1. Prueba en seco: no escribe nada; muestra los tensores recortados,
    #    los ndim nuevos y el desplazamiento (shift) que aplicaría
    python3 tools/gguf_fix_dims.py ~/.strix-serve/engines/gufo/models/<id>/<archivo>.gguf

    # 2. Aplicar: reescribe solo la cabecera, in-place, y guarda la
    #    original en <archivo>.gguf.hdr.bak (si ya existe, no lo pisa)
    python3 tools/gguf_fix_dims.py --apply ~/.strix-serve/engines/gufo/models/<id>/<archivo>.gguf
    python3 tools/gguf_fix_dims.py --apply ~/.strix-serve/engines/gufo/models/<id>/<archivo>-00002-of-00002.gguf

- `--force` salta el aviso de offsets fuera de la sección de datos (fichero
  truncado de prueba); en un GGUF completo no debería hacer falta.
- Para deshacer: restaura solo los primeros bytes, sin truncar el fichero:
  `dd if=<archivo>.gguf.hdr.bak of=<archivo>.gguf conv=notrunc`
  (un `cp` del `.hdr.bak` destruiría los datos del modelo).
- Tras parchear, carga el modelo con `strix-serve use <id>` o `add <id>` para
  comprobar que Gufo lo acepta.

</details>

Sampling recomendado por el autor del modelo: con thinking (`reasoning_effort`
`high`/`xhigh`), `temperature=1.0, top_p=0.95, top_k=20`; sin thinking (`off`),
`temperature=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`.

### Varios modelos a la vez (solo Gufo)

    strix-serve add <id> [contexto]   # otra instancia de Gufo con ese modelo
    strix-serve remove <id>           # detenerla
    strix-serve ps                    # modelos elegidos, estado, contexto y puerto

### Otras modalidades de Gufo

    strix-serve add <modalidad> <id>      # a la vez que el LLM
    strix-serve up --<modalidad> <id>     # como modelo principal, sin LLM
    strix-serve remove <modalidad> <id>   # detener solo esa

| Modalidad | Modelos de `strix-serve install` | Ruta | Contexto |
|---|---|---|---|
| `asr` | `qwen3-asr` | `/v1/audio/transcriptions` | sí |
| `tts` | `qwen3-tts` | `/v1/audio/speech` | sí |
| `embedding` | `embeddinggemma-2` | `/v1/embeddings` | no |
| `rerank` | `qwen3-reranker-0.6b` | `/v1/rerank` | no |
| `image` | `qwen-image-2.1`, `qwen-image-2.1-turbo` | `/v1/images/generations`, `/v1/images/edits` | no |
| `video` | `minimax-h3` | `/v1/video/generations` | no |
| `decision` | — | `/v1/systemone` | sí |
| `audio-generation` | `yue2-3b` (experimental) | `/v1/audio/music`, `/v1/audio/sound-effects` | no |
| `frame-postprocess` | — (experimental) | `/v1/images/upscale`, `/v1/videos/upscale`, `/v1/videos/interpolate` | no |
| `object-generation` | — (experimental) | `/v1/3d/generations` | no |

«Contexto: no» significa que Gufo no admite `--context` ahí: strix-serve no lo
pasa, y si lo indicas a mano lo rechaza. Todas las rutas funcionan también en
LiteLLM (4000), con la clave. Las de audio, imagen, embeddings y rerank se
enrutan por `model` (`gufo/<id>-<modalidad>`), así que puede haber varias
instancias; las demás van a la primera instancia de esa modalidad. LiteLLM solo
publica las rutas de lo que esté levantado.

Que quepan es cosa tuya: `minimax-h3` (144 GB) no cabe en la GPU y
`qwen-image-2.1` (33 GB) va muy justo junto a un LLM grande. Si no carga, `add`
retira la instancia y el LLM sigue.

### Voz a la vez que el LLM (ASR y TTS)

    strix-serve add asr <id> [contexto]   # voz a texto: gufo serve asr
    strix-serve add tts <id> [contexto]   # texto a voz: gufo serve tts
    strix-serve add asr <id> --dry-run    # imprime la unidad y no toca nada
    strix-serve remove asr <id>           # detener solo esa

El mismo modelo puede estar como `asr` y como `tts` a la vez (y como LLM): cada
instancia tiene su unidad, su puerto y su nombre.

| | LLM | ASR | TTS |
|---|---|---|---|
| Unidad y contenedor | `stack-gufo-<id>` | `stack-gufo-<id>-asr` | `stack-gufo-<id>-tts` |
| Nombre en la API | `gufo/<id>` | `gufo/<id>-asr` | `gufo/<id>-tts` |
| Registros | `logs gufo-<id>` | `logs gufo-<id>-asr` | `logs gufo-<id>-tts` |

- El puerto sale del orden, como en las demás (8081, 8082…); si está ocupado,
  `add` lo dice y no cambia nada.
- Sin contexto se usa el de Gufo para voz (1024 en ASR, 4096 en TTS), no el del
  LLM. Tampoco llevan drafter ni `--cache-ram-bytes`, y no cuentan para repartir
  la caché: añadir voz no cambia ni reinicia el LLM principal.
- `down` las para, `up gufo` las recupera, y `up <modelo>` o pasar a Halogen las
  descartan, igual que al resto de instancias adicionales.
- `up` también acepta la modalidad como sufijo: `strix-serve up <llm> <id>:asr <id>:tts`.

A través de LiteLLM (4000) hay que indicar `model`, que es lo que decide la instancia:

    curl -H "Authorization: Bearer $CLAVE" -F file=@audio.wav -F language=es \
      -F model=gufo/<id>-asr http://127.0.0.1:4000/v1/audio/transcriptions
    curl -H "Authorization: Bearer $CLAVE" -H 'Content-Type: application/json' \
      -d '{"model":"gufo/<id>-tts","input":"Hola","voice":"spa","response_format":"wav"}' \
      http://127.0.0.1:4000/v1/audio/speech -o voz.wav

(`voice` depende del modelo; `spa` es de SeamlessM4T v2.)

Ejemplo con SeamlessM4T v2, que necesita su extensión de
[gufo-extensions](https://github.com/EroPerez/gufo-extensions):

    strix-serve gufo extension install <gufo-extensions>/extensions/seamless_m4t_v2 --yes
    mkdir -p ~/.strix-serve/engines/gufo/models/seamless-m4t-v2
    cp --reflink=auto seamless-m4t-v2-large-f16.gguf ~/.strix-serve/engines/gufo/models/seamless-m4t-v2/
    strix-serve add asr seamless-m4t-v2
    strix-serve add tts seamless-m4t-v2

Copia el GGUF, no lo enlaces: el contenedor solo ve la carpeta de modelos. Deja
uno solo por carpeta.

### Actualizar Gufo

    strix-serve update                # descarga, recompila y reinicia
    strix-serve update --no-restart   # deja el reinicio para cuando quieras

Descarga la última imagen de Gufo, recompila las extensiones instaladas (cada una
se compila para una versión concreta de Gufo) y reinicia, de una en una, las
instancias que corrían con la anterior, incluido el LLM. Si ya está todo al día
no toca nada, y las instancias que tenías paradas siguen paradas.

Las extensiones se compilan en una copia: si alguna falla, no se reinicia nada y
se conserva la versión anterior. Si una instancia que funcionaba no arranca con
la nueva, vuelve a la imagen y a las extensiones de antes. Las extensiones se
recompilan desde la copia que guardó Gufo; si cambias su código, instálala otra
vez. La imagen antigua queda en el disco (`podman image prune` la borra).

No actualiza Halogen, que lleva la versión fijada, ni el propio strix-serve.

### Métricas (tok/s)

    strix-serve metrics

Lee el `/metrics` de cada instancia en marcha y muestra una fila por modelo:

| Columna | Significado |
|---|---|
| GEN | tokens/s de generación (instantánea, último segmento) |
| MEDIA | tokens/s de generación desde el arranque |
| PROMPT | tokens/s de procesado de prompt |
| DRAFT | % de aceptación del drafter especulativo (DFlash2/lookup) |
| KV | % de uso de la caché KV |
| PET | peticiones en curso |

Para ver tok/s de una sola petición, el propio cliente OpenAI suele imprimirlos
(`usage.completion_tokens / segundos`); `metrics` sirve para vigilar el stack en
general o comparar modelos.

### Comandos de gufo

    strix-serve gufo <comando>   # cualquier comando de gufo, con GPU

Ejecuta `gufo` dentro del contenedor con acceso a la GPU y a los modelos de Gufo
(montado en `/models`); funciona con comandos interactivos (`chat`, `prompt`)
y con los que no expone el stack: `diagnose`, `bench`, `eval`, `transcribe`,
`speak`, `decide`, `video`, `extension`, `model clean`…

    strix-serve gufo diagnose
    strix-serve gufo model clean          # lista basura en models/ (borrar: --delete)
    strix-serve gufo bench --model /models/qwen4-35b-a3b-q4/Qwen4-35B-A3B-Q4_K_M.gguf

#### Extensiones propias

Las extensiones de Gufo (SeamlessM4T v2, SeamlessExpressive) y el conversor a GGUF viven
en su propio repositorio, [EroPerez/gufo-extensions](https://github.com/EroPerez/gufo-extensions).
Clónalo e instala una desde su carpeta:

    git clone https://github.com/EroPerez/gufo-extensions
    strix-serve gufo extension install gufo-extensions/extensions/seamless_m4t_v2 --yes
    strix-serve gufo extension list

La carpeta local se monta en el contenedor y la extensión queda instalada en
`~/.strix-serve/engines/gufo/extensions`, que también ven `gufo` y las units del
stack. Tras instalar, reinicia con `strix-serve up` para que el servidor la cargue.

Con Halogen corriendo está bloqueado (no hay GPU para un segundo proceso). Con
Gufo también conviene parar el stack antes (`strix-serve down`) para los benches.

### Contexto

Al usar el menú de `up`, para cada modelo elegido pregunta el contexto. Enter deja el que
tenía (256k la primera vez). Acepta `32k`, `128k`, `1m` o un número de tokens (máximo `1m`).

| Modelo | Máximo |
|---|---|
| `qwen4-35b-a3b-q4` | 1m (cargó; reserva unos 23 GB para el contexto) |
| `qwen27-q4` | 256k (con más, Gufo no lo carga) |
| otros | sin probar |

Con Qwen4 a 1m, puede que no quepa un segundo modelo.

Sin menú:

    strix-serve up qwen4-35b-a3b-q4:128k qwen27-q4:32k   # uno por modelo
    strix-serve up -c 64k all                            # el mismo para todos
    strix-serve up --halogen -c 131072                   # halogen (HALOGEN_CTX)
    strix-serve add qwen27-q4 32k

El contexto se recuerda por modelo (`state/contexts`); el de Halogen, en la
clave `halogen`. No se ha probado una conversación que llene 256k ni 1m.

## Opciones de up

| Opción | Qué hace |
|---|---|
| `-c, --ctx 128k` | contexto (admite `32k`, `1m`, `262144`) |
| `--port 8081` | puerto de la API del motor principal |
| `--halogen` / `--gufo` | elige motor |
| `--npu` | modelos pequeños en la NPU (solo Halogen) |
| `--halo-model <m>` | repo de HF o `.hgn` de Halogen |
| `--profile <n>` | aplica un perfil |
| `--chat` / `--no-chat` | fuerza el chat sin abrir el menú |
| `--dry-run` | imprime la unidad Quadlet generada y no levanta nada |
| `--force`, `--yes` | no pregunta: libera la GPU aunque haga falta matar procesos |

## OpenCode

Configurado en `~/.config/opencode/opencode.jsonc` para usar el modelo principal
directamente en el puerto 8080 (copia anterior: `opencode.jsonc.bak`).
OpenCode tiene `limit.context` en 262144. Si levantas el modelo principal con menos,
baja ese valor o las conversaciones largas fallarán.

## Compartir en la red local

Por defecto los puertos del stack se publican en toda la red local: otros
equipos pueden usar el chat, LiteLLM y los modelos directamente con la IP del
host. `strix-serve ps` muestra la columna RED LOCAL con esas direcciones.

    strix-serve lan off    # volver a escuchar solo en 127.0.0.1
    strix-serve lan on     # volver a publicar en la red local

- La elección queda guardada (`state/lan`) y la respeta el próximo `up`;
  `lan on|off` además reinicia lo que esté corriendo para aplicarla en el momento.
- Con firewalld activo hay que abrir los puertos para que conecten:

      sudo firewall-cmd --permanent --add-port=3000/tcp --add-port=4000/tcp --add-port=8080-8099/tcp
      sudo firewall-cmd --reload

- La API exige clave (ver `keys`) y el chat pide cuenta, pero el acceso directo
  al modelo (8080, 8081…) no lleva autenticación: en una red que no controlas,
  usa `lan off`. Halogen tampoco trae clave salvo que pongas `HALOGEN_API_KEY`.

## Compartir por Cloudflare

    strix-serve share         # publica el chat; si está apagado, publica la API
    strix-serve share api     # publica LiteLLM (API y panel /ui)
    strix-serve unshare       # cortar el acceso público

- Cada `share` crea una dirección temporal `*.trycloudflare.com`.
- Hay **un solo túnel**: `share api` sustituye al del chat, y viceversa.
- Si el chat está apagado, `share` sin destino publica la API (ver `chat on|off`).
- Antes de publicar, crea tu cuenta de administrador en el chat.
- El registro del chat está cerrado: las demás cuentas se crean desde su panel de administración.
- En la API, no compartas la clave maestra: crea una clave por persona o aplicación
  en el panel (*Virtual Keys*).

Dominio propio: crea un túnel en Cloudflare, pon su token en `TUNNEL_TOKEN=` en `.env`
y configura allí el destino `http://stack-webui:8080` (chat) o `http://stack-litellm:4000` (API).

## Memoria de la GPU (TTM/GTT)

En Strix Halo la RAM es unificada. Si la BIOS reserva mucha VRAM dedicada
(*UMA Frame Buffer Size*), el sistema operativo ve menos RAM y el kernel recorta
el GTT: con 96 GB en BIOS, Linux solo veía 30,96 GB y el GTT quedaba en 31,7 GB.
Los parámetros `ttm.pages_limit=...` y `amdgpu.gttsize=...` de guías antiguas
estaban pensados para 128 GB visibles y el kernel los ignoraba en parte.

La configuración recomendada es dejar la reserva de BIOS al mínimo (0,5–1 GB) y
limitar con TTM la memoria que la GPU puede mapear; ese límite no reserva
memoria, se asigna bajo demanda.

### Paquetes necesarios (Fedora)

Para usar `amd-ttm` (opcional; `tools/ttm-config` no lo necesita):

    sudo dnf install -y python3-devel systemd-devel pipx
    pipx install amd-debug-tools

`python3-devel` aporta `Python.h` y `systemd-devel` la cabecera de libsystemd que
usa `cysystemd` al compilarse desde el código fuente (sin rueda precompilada).
En Debian/Ubuntu son `python3-dev` y `libsystemd-dev`; el paquete de `pipx` es
`pipx`.

### Ajuste

1. En la BIOS, `Advanced → GFX Configuration → UMA Frame Buffer Size` al mínimo
   (0,5 GB o 1 GB). Guardar y arrancar.
2. Instalar el script y fijar el límite (en este PC, 100 GiB):

       sudo install -m 755 tools/ttm-config /usr/local/bin/ttm-config
       ttm-config                  # estado actual
       ttm-config --dry-run set 100
       sudo ttm-config set 100     # escribe ttm.pages_limit y ttm.page_pool_size
       sudo reboot

`ttm-config` actualiza todas las entradas de arranque con `grubby` (más
`/etc/default/grub` y `/etc/kernel/cmdline`), elimina el obsoleto
`amdgpu.gttsize`, hace copia en `/etc/ttm-config-backups/` y no permite superar
el 90 % de la RAM visible salvo con `--force`. `sudo ttm-config clear` vuelve al
valor por defecto del kernel (50 % de la RAM visible).

Equivalente manual:

    sudo grubby --update-kernel=ALL --remove-args="amdgpu.gttsize ttm.pages_limit ttm.page_pool_size"
    sudo grubby --update-kernel=ALL --args="ttm.pages_limit=26214400 ttm.page_pool_size=26214400"

Páginas = GiB × 262144 (páginas de 4 KiB):

| GTT | `pages_limit` | RAM visible con 128 GB (BIOS 1 GB) | Margen para el SO |
|---:|---:|---:|---:|
| 96 GiB | `25165824` | 124,4 GB | ~28 GB |
| 100 GiB | `26214400` | 124,4 GB | ~24 GB |
| 112 GiB | `29360128` | 124,4 GB | ~12 GB |
| 120 GiB | `31457280` | 124,4 GB | ~4 GB |

### Comprobar

    ttm-config status
    amd-ttm
    free -h
    cat /sys/class/drm/card*/device/mem_info_gtt_total
    journalctl -k -b | grep -E 'VRAM|GTT|Capping'

Después del cambio en este equipo: 124,43 GB visibles, 1024M de VRAM, 102400M
de GTT y sin avisos de `deprecated`, `unusual` ni `Capping GTT`.

### Aviso de `gufo diagnose`

Gufo avisa si el GTT está por debajo de `RAM visible − 4 GiB`. Con 1 GB en BIOS
y 128 GB son unos 120,43 GiB; el aviso propone
`amdgpu.gttsize=123322 ttm.pages_limit=31570432`. No hace falta `amdgpu.gttsize`
(está deprecado y solo añade avisos del kernel): basta `ttm.pages_limit`.

Con 100 GiB el aviso aparece a propósito, porque quedan ~24 GB para el SO. Si
hace falta un techo mayor (modelos de más de 100 GiB):

    ttm-config --dry-run set 120.431884765625 --force
    sudo ttm-config set 120.431884765625 --force
    sudo reboot

Eso deja `ttm.pages_limit=31570496` (`RAM − 4 GiB`, el 96,8 % de la RAM visible,
por eso exige `--force`) y solo ~4 GB de margen para el sistema. Un valor
intermedio de 112 GiB (`29360128`) deja ~12 GB, pero el aviso de Gufo sigue
saliendo porque su umbral es 120,43 GiB.

## Problemas

    strix-serve logs                # el motor (gufo o halogen)
    strix-serve logs gufo           # también: litellm, webui, db, tunnel
    strix-serve logs gufo-qwen27-q4 # una instancia adicional (de voz: gufo-<id>-asr)
    strix-serve logs halogen        # diario del servicio (sigue aunque el contenedor muera)

- *Puerto 8080 ocupado:* no ejecutes a mano `podman run … gufo serve` con el stack arrancado.
- *Halogen se reinicia una y otra vez:* mira `strix-serve logs halogen`; si dice
  `refusing to pin`, falta RAM (ver [Memoria](#memoria)). `strix-serve down` lo para.
- *`Unit stack-gufo.service not found`:* Quadlet rechazó la unidad. Este comando
  dice por qué:
  `/usr/lib/systemd/system-generators/podman-system-generator --user --dryrun`
- *Un modelo no carga:* `use` vuelve al anterior y `add` retira la instancia nueva.
- *Gufo no ve la GPU:* `sudo setsebool -P container_use_devices true` permite que los
  contenedores usen dispositivos (afecta a **todos** los contenedores del PC).
- *Halogen no arranca con `--npu`:* falta el reloj de fábrica sostenido;
  `strix-serve doctor --npu` dice qué.
- *La GPU "sigue ocupada" tras un `down`:* dale unos segundos; si persiste, mira
  `strix-serve doctor` y `podman ps`.
- *`gufo diagnose` avisa de límite GTT bajo:* aplica la configuración de
  [Memoria de la GPU (TTM/GTT)](#memoria-de-la-gpu-ttmgtt).

## Probado en

Pruebas hechas entre el 16 y el 20 de diciembre de 2026.

| Componente | Versión o dato |
|---|---|
| Sistema | Fedora Linux 45 (Workstation), kernel 7.3.9-300.fc45.x86_64 |
| CPU / GPU | AMD Ryzen AI Max+ 395, Radeon 8060S (gfx1151) |
| Memoria | 128 GB LPDDR5X; durante las pruebas, 96 GB en BIOS y ~31 GB para el sistema; después, 1 GB en BIOS + 100 GiB de GTT (ver [Memoria de la GPU](#memoria-de-la-gpu-ttmgtt)) |
| Podman | 6.2.1 (rootless, `crun`) |
| Gufo | 0.43.0 (imagen de contenedor, ROCm 10.1.0) |
| Halogen | imagen 0.23.9: descarga probada con `qwen4-35b-a3b-ht4`; no cargó por falta de RAM |
| Otros | zsh 5.9.2, OpenCode 2.5.1, linux-firmware 20261124 |
| SELinux | Enforcing, `container_use_devices` activado |

### Ajustes del sistema que se hicieron

- Usuario en los grupos `video` y `render` (ya lo estaba).
- Memoria bloqueada sin límite, en `/etc/systemd/system/user@.service.d/memlock.conf`
  y `/etc/security/limits.d/90-gufo.conf`. El stack arrancó sin haber reiniciado todavía.
- `container_use_devices` se activó, aunque `gufo diagnose` ya veía la GPU sin él.
  El stack no se ha probado con ese ajuste desactivado.

`gufo diagnose` dio el equipo como compatible, con dos avisos: límite GTT bajo
y NPU no accesible (no se usa). El límite GTT se corrigió después con
`tools/ttm-config` (ver [Memoria de la GPU](#memoria-de-la-gpu-ttmgtt)).

### Resultados

| Prueba | Resultado |
|---|---|
| Qwen3.8 27B sin aceleración | 12,3 tokens/s |
| Qwen3.8 27B con DFlash2 | 34 a 42 tokens/s |
| Qwen4 35B con DFlash2 | unos 92 tokens/s |
| Los dos a la vez, una petición a cada uno | unos 58 (Qwen4) y 24 (Qwen3.8) tokens/s |
| API de LiteLLM sin clave | rechazada (401) |
| Cloudflare, chat y API | accesibles desde la dirección pública |
| Contexto 256k | cargaron los dos modelos |
| Contexto 1m | carga Qwen4; Qwen3.8 no |

Son pruebas sueltas con preguntas distintas, no un benchmark: sirven de orientación.

**Sin probar:** arranque tras reiniciar el PC, `autostart`, túnel con dominio propio,
envío de imágenes, herramientas de OpenCode y conversaciones que llenen el contexto.

`strix-serve` sí se probó de punta a punta con Gufo (`up`, `down`, `status`, `ps`,
`metrics`, `doctor`, `component`, `profiles` y peticiones directas y a través de
LiteLLM). De Halogen se probó la generación del servicio y la descarga de imagen
y pesos; no la carga del modelo ni la API. `up gufo` y `up halogen` solo se han
probado con `--dry-run`.

## Archivos

| Ruta | Contenido |
|---|---|
| `install.sh` | el instalador: crea `~/.strix-serve`, mueve los modelos, copia el estado, instala el binario y vuelve a levantar el stack |
| `Makefile` | compila en release y ejecuta: `make release`, `make run [ARGS=...]` y `make clean` |
| `.github/workflows/release.yml` | al subir un tag `v*`, compila ambos CLI con `cosmocc 5.1.0` y adjunta `strix-serve.exe` y `gufo-stack.exe` a la release |
| `strix-serve.c` | fuente de `strix-serve.exe`. Recompilar: `make release` (toolchain en `~/.local/opt/cosmocc/bin`, en el PATH; descarga en <https://github.com/jart/cosmopolitan/releases>) |
| `strix-serve.exe` | binario compilado, no versionado: lo genera `make release` o se descarga de GitHub Releases; `install.sh` lo copia a `~/.strix-serve/bin/strix-serve` |
| `strix-serve/` | prototipo en Python (referencia de comportamiento, sin mantener) |
| `gufo-stack.c` | fuente del stack original, con un solo motor (ver [gufo-stack](#gufo-stack-el-original)); su binario `gufo-stack.exe` se genera con `make release` o se descarga de GitHub Releases |
| `tools/gguf_fix_dims.py` | parchea la cabecera de GGUF con tensores 4D (ver [modelos propios](#modelos-propios-no-vienen-de-strix-serve-install)) |
| `tools/ttm-config` | configura el límite TTM/GTT (`status`, `set <GiB>`, `clear`, `--dry-run`) y lo persiste en las entradas de arranque (ver [Memoria de la GPU](#memoria-de-la-gpu-ttmgtt)) |
| `completion.zsh` | autocompletado de zsh (gufo-stack y strix-serve) |
| `~/.strix-serve/bin/` | el binario instalado y el autocompletado |
| `~/.strix-serve/state/` | estado y secretos: `.env`, `litellm.yaml`, `db.env`, `litellm.env`, `webui.env`, `model`, `modality`, `extra`, `contexts`, `chat`, `lan`, `autostart`, `engine`, `port`, `npu`, `served`, `halo-model`, `components`, `profiles` |
| `~/.strix-serve/engines/gufo/` | `models/` (los GGUF) y `config` (su configuración) |
| `~/.strix-serve/engines/halogen/` | `models/` (los `.hgn`) y `config` |
| `~/.config/containers/systemd/stack*` | servicios generados |
| volúmenes `stack-db`, `stack-webui` | datos de LiteLLM y del chat |

## gufo-stack (el original)

`gufo-stack.exe` es el mismo stack con un solo motor (Gufo). Se mantiene por
compatibilidad, pero **strix-serve es el que se sigue desarrollando**.

Ojo después de pasar el instalador: los modelos se movieron a
`~/.strix-serve/engines/gufo/models`, así que gufo-stack ya no los encuentra.
Si lo usas, dile dónde están:

    GUFO_MODELS="$HOME/.strix-serve/engines/gufo/models" gufo-stack up

Además, `install.sh` **copió** (no movió) el estado a `~/.strix-serve/state/`,
así que cada uno mantiene el suyo: lo que cambies en uno no se ve en el otro.
Quédate con strix-serve.

Diferencias: gufo-stack no tiene Halogen, ni `doctor`, ni `component`, ni
perfiles, ni `--port`/`--dry-run`. En `gufo-stack.c` se arregló lo mismo que se
encontró al escribir strix-serve (`envval` leía el `.env` hasta el final, y el
`systemctl` de parada abortaba si alguna unit faltaba).

    alias gufo-stack="$HOME/gufo/stack/gufo-stack.exe"
