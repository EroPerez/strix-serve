"""Motor Halogen (peonist-ai): imagen ghcr.io/peonist-ai/halogen-flash-server.

El servidor no acepta argumentos: el modelo entra por variables de entorno
  - HALOGEN_DOWNLOAD=<repo de HF>  (descarga los pesos al arrancar)
  - HALOGEN_CHECKPOINT=<fichero>   (checkpoint .hgn ya presente en /models)
y opcionalmente HALOGEN_NPU_MODELS para los modelos pequenos en la NPU.
El puerto del contenedor es fijo (8731); la CLI publica el puerto del host
contra ese.
"""

from __future__ import annotations

from pathlib import Path

from strix_serve.engines.base import Engine, EngineError
from strix_serve.models import LaunchSpec, ModelEntry

REPO_ENV = "HALOGEN_DOWNLOAD"
FILE_ENV = "HALOGEN_CHECKPOINT"
NPU_ENV = "HALOGEN_NPU_MODELS"


FILE_SUFFIXES = (".hgn", ".gguf", ".safetensors", ".bin", ".pt", ".pth")


def is_repo_id(model: str) -> bool:
    """repo de Hugging Face (org/nombre) frente a un fichero local (.hgn...)."""
    lowered = model.lower()
    if lowered.endswith(FILE_SUFFIXES):
        return False
    return "/" in model


class HalogenEngine(Engine):
    def list_models(self, models_dir: Path) -> list[ModelEntry]:
        """Checkpoints (.hgn y otros formatos) presentes en models_dir."""
        if not models_dir.is_dir():
            return []
        entries: list[ModelEntry] = []
        for path in sorted(models_dir.rglob("*")):
            if path.is_file() and path.name.lower().endswith(FILE_SUFFIXES):
                entries.append(
                    ModelEntry(
                        str(path.relative_to(models_dir)),
                        path.stat().st_size,
                    )
                )
        return entries

    def resolve_model(self, spec: LaunchSpec, container: bool) -> str:
        # el valor viaja en el entorno, no en el comando
        return spec.model

    def estimate_bytes(self, spec: LaunchSpec) -> int:
        if spec.model_size_gib > 0:
            return int(spec.model_size_gib * 1024**3)
        if self.config.model_size_gib > 0:
            return int(self.config.model_size_gib * 1024**3)
        # si el checkpoint esta en disco, medirlo
        candidate = Path(spec.models_dir).expanduser() / spec.model
        if candidate.is_file():
            return candidate.stat().st_size
        parent = Path(spec.models_dir).expanduser()
        if not is_repo_id(spec.model) and parent.is_dir():
            for path in parent.rglob("*"):
                if path.is_file() and path.name == spec.model:
                    return path.stat().st_size
        return 0

    def build_plan(self, spec: LaunchSpec, runtime_name: str) -> Plan:
        plan = super().build_plan(spec, runtime_name)
        # elegir la variable de modelo correcta y quitar la otra
        env = {k: v for k, v in plan.env.items() if k not in (REPO_ENV, FILE_ENV)}
        if is_repo_id(spec.model):
            env[REPO_ENV] = spec.model
        else:
            env[FILE_ENV] = spec.model
        if spec.npu:
            # los modelos NPU llegan en spec.env (perfil) o se dejan tal cual
            pass
        plan.env = env
        if runtime_name == "native" and not plan.command:
            raise EngineError(
                "halogen es una imagen cerrada: para runtime nativo define "
                "[engines.halogen].command en el config.toml"
            )
        return plan
