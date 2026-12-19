"""Motor base: convierte una LaunchSpec en un Plan lanzable."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from strix_serve.models import EngineConfig, LaunchSpec, ModelEntry
from strix_serve.runtime import Plan


class EngineError(Exception):
    """Error de preparacion del motor mostrado al usuario."""


class Engine(ABC):
    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    @property
    def name(self) -> str:
        return self.config.name

    def _mapping(self, spec: LaunchSpec, model: str, models_dir: str) -> dict[str, str]:
        return {
            "model": model,
            "host": spec.host,
            "port": str(spec.port),
            "ctx": str(spec.ctx),
            "quant": spec.quant,
            "models_dir": models_dir,
            "mount": self.config.models_mount,
            "engine": spec.engine,
        }

    @staticmethod
    def _render(tokens: list[str], mapping: dict[str, str]) -> list[str]:
        return [token.format_map(mapping) for token in tokens]

    @staticmethod
    def _render_env(env: dict[str, str], mapping: dict[str, str]) -> dict[str, str]:
        return {key: value.format_map(mapping) for key, value in env.items()}

    @abstractmethod
    def resolve_model(self, spec: LaunchSpec, container: bool) -> str:
        """Valor de {model} segun el motor (ruta o identificador)."""

    @abstractmethod
    def estimate_bytes(self, spec: LaunchSpec) -> int:
        """Tamano estimado del modelo en bytes (0 = desconocido)."""

    def list_models(self, models_dir: Path) -> list[ModelEntry]:
        """Modelos disponibles en disco (para el comando models)."""
        return []

    def build_plan(self, spec: LaunchSpec, runtime_name: str) -> Plan:
        """Plan generico: comando + entorno + dispositivos."""
        container = runtime_name in ("podman", "docker")
        model = self.resolve_model(spec, container)
        models_dir = str(Path(spec.models_dir).expanduser())
        mapping = self._mapping(spec, model, models_dir)
        command = self._render(list(self.config.command), mapping)
        if container and not command and not self.config.image:
            raise EngineError(
                f"el motor {self.name} no tiene image ni command; revisa el config.toml"
            )
        if not container and not command:
            raise EngineError(
                f"el motor {self.name} no define command para uso nativo; "
                f"anadelo en [engines.{self.name}]"
            )
        env = self._render_env(dict(self.config.env), mapping)
        env.update(spec.env)
        devices = list(self.config.devices) if container else []
        return Plan(
            command=command,
            env=env,
            devices=devices,
            container_port=self.config.container_port,
            models_dir=models_dir,
            models_mount=self.config.models_mount,
            models_readonly=self.config.models_readonly,
            image=self.config.image if container else "",
            timeout_start=self.config.timeout_start,
        )

    def ready_paths(self) -> list[str]:
        return list(self.config.ready_paths) or list(self.config.health_paths)

    def health_paths(self) -> list[str]:
        return list(self.config.health_paths)

    def served_model(self, spec: LaunchSpec) -> str:
        """Id que /v1/models debe listar antes de dar por listo el arranque."""
        return self.config.served_model_name
