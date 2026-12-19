"""Tipos de datos compartidos por todos los modulos."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Level(str, Enum):
    OK = "ok"
    WARN = "warn"
    ERROR = "error"


@dataclass
class Check:
    """Resultado de una comprobacion de doctor."""

    level: Level
    name: str
    detail: str

    @property
    def failed(self) -> bool:
        return self.level is Level.ERROR


@dataclass
class EngineConfig:
    """Configuracion declarativa de un motor (seccion [engines.<nombre>])."""

    name: str
    image: str = ""
    binary: str = ""
    # Plantilla de argumentos; {model} {host} {port} {ctx} {quant} {models_dir}
    command: list[str] = field(default_factory=list)
    # Variables de entorno con las mismas plantillas que command
    env: dict[str, str] = field(default_factory=dict)
    devices: list[str] = field(default_factory=lambda: ["/dev/kfd", "/dev/dri"])
    container_port: int = 8080
    health_paths: list[str] = field(default_factory=lambda: ["/v1/models"])
    # Rutas a comprobar tras arrancar (200 = listo)
    ready_paths: list[str] = field(default_factory=list)
    npu: bool = False
    # Tamaño estimado (GiB) del modelo si no se puede medir en disco
    model_size_gib: float = 0.0
    # Directorio de modelos propio del motor (si, sustituye al de defaults)
    models_dir: str = ""
    # Halogen descarga los pesos al arrancar: su montaje no puede ser solo lectura
    models_readonly: bool = True
    # Montaje de modelos dentro del contenedor
    models_mount: str = "/models"
    # Nombre servido por la API (para verificar el healthcheck)
    served_model_name: str = ""
    timeout_start: int = 600


@dataclass
class Profile:
    """Preset declarativo (seccion [profiles.<nombre>])."""

    name: str
    engine: str
    model: str
    ctx: int = 32768
    port: int = 8080
    quant: str = ""
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    npu: bool = False
    model_size_gib: float = 0.0


@dataclass
class Defaults:
    """Valores por defecto de la seccion [defaults]."""

    engine: str = "gufo"
    host: str = "0.0.0.0"
    port: int = 8080
    ctx: int = 32768
    models_dir: str = "~/.cache/huggingface"
    runtime: str = "auto"  # auto | podman | docker | native
    health_timeout: int = 600
    health_interval: float = 3.0
    stop_timeout: int = 30
    npu: bool = False


@dataclass
class Config:
    """Configuracion completa cargada de config.toml."""

    defaults: Defaults
    engines: dict[str, EngineConfig]
    profiles: dict[str, Profile]
    path: str


@dataclass
class ModelEntry:
    """Modelo encontrado en disco (lo lista el comando models)."""

    name: str  # id del modelo (gufo) o ruta relativa del fichero (halogen)
    size_bytes: int = 0
    detail: str = ""  # componentes detectados, registro, etc.


@dataclass
class LaunchSpec:
    """Especificacion resuelta de una instancia a levantar."""

    engine: str
    model: str
    ctx: int
    port: int
    host: str
    quant: str = ""
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    runtime: str = "auto"
    models_dir: str = "~/.cache/huggingface"
    npu: bool = False
    profile: str = ""
    health_timeout: int = 600
    health_interval: float = 3.0
    stop_timeout: int = 30
    model_size_gib: float = 0.0


@dataclass
class InstanceState:
    """Estado persistido de la instancia gestionada (state.json)."""

    engine: str
    model: str
    ctx: int
    port: int
    host: str
    runtime: str  # podman | docker | native
    handle: str  # nombre de contenedor o pid como texto
    started_at: float  # epoch seconds
    profile: str = ""
    quant: str = ""
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    npu: bool = False
    log_path: str = ""  # solo runtime nativo
    models_dir: str = ""

    @property
    def endpoint(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}/v1"
