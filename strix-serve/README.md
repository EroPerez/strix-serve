# strix-serve (versión Python, de referencia)

> **Nota:** la implementación que se mantiene y sustituirá a `gufo-stack` es la
> de C/Cosmopolitan: [`../strix-serve.c`](../strix-serve.c) → `../strix-serve.exe`
> (mismos comandos de gufo-stack, stack con componentes opcionales y soporte de
> Halogen). Este directorio es el primer prototipo en Python y se queda como
> referencia de comportamiento.

CLI para levantar, detener, monitorizar y **alternar** entre dos motores de
inferencia locales en una máquina AMD Strix Halo (gfx1151, memoria unificada):

| Motor | Imagen | Notas |
|---|---|---|
| **Gufo** | `ghcr.io/gufo-org/toolboxes/gufo-runtime:latest` | GGUF, sirve en `:8080`, `/ready` + `/v1` |
| **Halogen** | `ghcr.io/peonist-ai/halogen-flash-server:0.23.9` | `.hgn`, escucha en `:8731` dentro del contenedor, NPU opcional |

Ambos exponen una **API compatible con OpenAI** en `http://<host>:<puerto>/v1`
y solo puede haber uno a la vez (misma GPU y memoria unificada): antes de
arrancar, `strix-serve` detecta quién ocupa la GPU/puerto (incluido el
`gufo-stack` actual, contenedores `stack-gufo*`) y lo detiene limpiamente tras
confirmar (o con `--force`).

## Instalación

Requisitos: Python ≥ 3.11, `podman` (preferido, rootless) o `docker`; para
`--runtime native`, el binario del motor en el PATH.

```sh
cd ~/gufo/stack/strix-serve
python3 -m venv .venv
.venv/bin/pip install -e .
```

Alias en `~/.zshrc`:

```sh
alias strix-serve="$HOME/gufo/stack/strix-serve/.venv/bin/strix-serve"
```

Configuración (opcional; sin ella se usan valores integrados):

```sh
mkdir -p ~/.config/strix-serve
cp config.example.toml ~/.config/strix-serve/config.toml
```

El ejemplo trae perfiles realistas para esta máquina: `qwen-coder`,
`qwen-long`, `halogen-flash`, `halogen-flash-npu` y `halogen-qwen27`.

## Uso

```sh
strix-serve doctor                     # comprobaciones de Strix Halo
strix-serve profiles                   # perfiles disponibles
strix-serve models                     # modelos en disco (gufo y halogen)

strix-serve up --profile qwen-coder    # arrancar desde un perfil
strix-serve up gufo --model qwen27-q4 --ctx-size 131072 --port 8081
strix-serve up halogen --model peonist-ai/halogen-qwen3.8-flash-next --npu
strix-serve up halogen --model qwen38-27b-ht4.hgn --extra-args="--some-flag v"

strix-serve status                     # motor, uptime, endpoint, health, memoria
strix-serve logs -f                    # logs en vivo de la instancia activa
strix-serve restart                    # parar y volver a levantar igual
strix-serve down                       # detener y liberar la memoria
```

`doctor` se ejecuta solo antes de cada `up` (omite con `--no-doctor`):

- `/dev/kfd` y `/dev/dri/renderD*` con permisos, grupos `render`/`video`;
- NPU (`/dev/accel/accel0`, módulo `amdxdna`, IOMMU, reloj de fabrica) si el
  perfil la usa (`--npu`);
- límite TTM (`ttm.pages_limit`) y cabida del modelo en carve-out VRAM + GTT;
- runtime disponible (podman rootless > docker > nativo) y puerto libre;
- SELinux `container_use_devices`, `memlock`, directorio de modelos.

### Convivencia con gufo-stack

`strix-serve` no toca LiteLLM ni el chat: solo los motores de GPU. Si
`stack-gufo` (u otra instancia) tiene la GPU o el 8080, `up` lo muestra en el
doctor como aviso, pide confirmación (en terminal) y lo detiene con
`systemctl --user stop` + `podman stop`; sin terminal hace falta `--force`.
Los contenedores de `strix-serve` llevan la label `strix-serve.managed=true`
y se limpian también en `down` si quedó alguno huérfano.

### Señales y códigos de salida

- `SIGINT`/`SIGTERM` durante el arranque: se detiene el contenedor recién
  lanzado para no dejar la GPU ocupada (sale con 130/143).
- Si el healthcheck se agota (`--health-timeout`, o `timeout_start` del
  motor: 600 s Gufo, 900 s Halogen), se muestran las últimas líneas del log y
  se libera la GPU (sale con 1).
- `up` toma un bloqueo (`state/lock`) para que no haya dos arranques a la vez.

## Estructura del proyecto

```
strix-serve/
├── pyproject.toml            # paquete + entry point strix-serve
├── config.example.toml       # ejemplo con perfiles Gufo/Halogen
├── README.md
└── src/strix_serve/
    ├── cli.py                # comandos typer: up down restart status logs doctor profiles models
    ├── lifecycle.py          # orquestación, señales, lock, healthcheck
    ├── config.py             # config.toml (defaults, engines, profiles)
    ├── models.py             # dataclasses compartidas
    ├── doctor.py             # pre-flight de Strix Halo
    ├── conflict.py           # quién tiene la GPU/puerto y cómo liberarlos
    ├── runtime.py            # podman | docker | nativo (misma interfaz)
    ├── health.py             # sondeo HTTP con timeout y reintentos
    ├── memory.py             # GTT/VRAM/TTM desde sysfs y /proc
    ├── state.py              # state.json atómico + bloqueo
    ├── output.py             # tablas y avisos rich
    └── engines/
        ├── base.py           # plantillas de comando/entorno {model} {ctx}…
        ├── gufo.py           # pesos .gguf, dflash2, mmproj, served-model-name
        └── halogen.py        # HALOGEN_DOWNLOAD/CHECKPOINT, NPU, puerto 8731
```

## Configuración rápida

`~/.config/strix-serve/config.toml` (ver `config.example.toml`):

```toml
[defaults]
engine = "gufo"
port = 8080
ctx = 262144
models_dir = "~/gufo/models"
runtime = "auto"

[engines.halogen]
models_dir = "~/.strix-serve/engines/halogen/models"     # motor con directorio propio
models_readonly = false             # primer arranque descarga los pesos

[profiles.qwen-coder]
engine = "gufo"
model = "qwen4-35b-a3b-q4"
ctx = 32768
```

Precedencia: flags de la CLI > `[profiles.*]` > `[engines.*]` > `[defaults]`.
Variables útiles: `STRIX_SERVE_CONFIG` (ruta alternativa del TOML) y
`STRIX_SERVE_STATE_DIR` (estado y bloqueo).
