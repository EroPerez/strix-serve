"""Motor Gufo: contenedor ghcr.io/gufo-org o binario local `gufo`."""

from __future__ import annotations

import json
from pathlib import Path

from strix_serve.engines.base import Engine, EngineError
from strix_serve.models import LaunchSpec, ModelEntry
from strix_serve.runtime import Plan

GGUF = ".gguf"
# entradas del directorio de modelos que no son modelos de texto
# (los almacenes internos de gufo y las extensiones de voz/imagen/embedding)
SKIP_PREFIXES = (
    "blobs", "downloads", "embeddinggemma", "qwen3-asr", "qwen3-tts",
    "qwen3-reranker", "qwen-image", "minimax-h3",
)


def _registry_ids(models_dir: Path) -> set[str]:
    """ids registrados en installed.json (conjunto vacio si no se puede leer)."""
    registry = models_dir / "installed.json"
    if not registry.exists():
        return set()
    try:
        data = json.loads(registry.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    items = None
    if isinstance(data, dict):
        items = data.get("models", data)
    elif isinstance(data, list):
        items = data
    if isinstance(items, list):
        return {
            item["id"] for item in items
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
    if isinstance(items, dict):
        return set(items)
    return set()


def _find_gguf(directory: Path, mode: int) -> str | None:
    """Busca un .gguf en el directorio del modelo; mode:
    0 = pesos (sin dflash ni mmproj), 1 = dflash2, 2 = mmproj.
    Con archivos divididos (-00001-of-) prefiere la primera parte.
    Primero mira el nivel superior y luego subcarpetas (p. ej. UD-Q4_K_XL/).
    """
    if not directory.is_dir():
        return None

    def scan(paths) -> tuple[str | None, str | None]:
        found: str | None = None
        first_part: str | None = None
        for entry in paths:
            if not entry.is_file():
                continue
            name = entry.name
            if not name.lower().endswith(GGUF):
                continue
            rel = str(entry.relative_to(directory))
            lower = name.lower()
            if mode == 0:
                if "dflash" in lower or "mmproj" in lower:
                    continue
                if "00001-of" in lower:
                    first_part = rel
                    break
            elif mode == 1:
                if "dflash2" not in lower:
                    continue
            else:
                if "mmproj" not in lower:
                    continue
            if found is None:
                found = rel
        return found, first_part

    found, first_part = scan(sorted(directory.iterdir()))
    if found is None and first_part is None:
        found, first_part = scan(sorted(directory.rglob("*.gguf")))
    if mode == 0 and first_part:
        return first_part
    return found


class GufoEngine(Engine):
    def _model_dir(self, spec: LaunchSpec) -> Path:
        return Path(spec.models_dir).expanduser() / spec.model

    def list_models(self, models_dir: Path) -> list[ModelEntry]:
        """Modelos en disco: carpetas de models_dir (menos las internas).

        Los registrados en installed.json se marcan; el tamano es el del
        directorio completo, como du -sh.
        """
        if not models_dir.is_dir():
            return []
        registered = _registry_ids(models_dir)
        entries: list[ModelEntry] = []
        for child in sorted(models_dir.iterdir()):
            if not child.is_dir() or child.name.startswith(SKIP_PREFIXES):
                continue
            total = sum(p.stat().st_size for p in child.rglob("*") if p.is_file())
            entries.append(
                ModelEntry(
                    child.name,
                    total,
                    "registrado" if child.name in registered else "",
                )
            )
        return entries

    def _registered(self, spec: LaunchSpec) -> bool:
        """¿Gufo registra el modelo en su installed.json?"""
        registry = Path(spec.models_dir).expanduser() / "installed.json"
        if not registry.exists():
            return False
        try:
            data = json.loads(registry.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        items = None
        if isinstance(data, dict):
            items = data.get("models", data)
        elif isinstance(data, list):
            items = data
        if isinstance(items, list):
            return any(
                isinstance(item, dict) and item.get("id") == spec.model
                for item in items
            )
        if isinstance(items, dict):
            return spec.model in items
        return False

    def resolve_model(self, spec: LaunchSpec, container: bool) -> str:
        # id registrado: gufo lo resuelve solo (contenedor y nativo)
        if self._registered(spec):
            return spec.model
        directory = self._model_dir(spec)
        weights = _find_gguf(directory, 0)
        if weights is None:
            raise EngineError(
                f"no hay ningun .gguf de pesos en {directory} "
                f"(¿el modelo '{spec.model}' esta instalado?)"
            )
        if container:
            # en contenedor la ruta es /models/<id>/<archivo>
            return f"{self.config.models_mount}/{spec.model}/{weights}"
        return str(directory / weights)

    def estimate_bytes(self, spec: LaunchSpec) -> int:
        directory = self._model_dir(spec)
        if not directory.is_dir():
            return int(self.config.model_size_gib * 1024**3)
        total = 0
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() == GGUF:
                total += path.stat().st_size
        return total

    def served_model(self, spec: LaunchSpec) -> str:
        return f"gufo/{spec.model}"

    def build_plan(self, spec: LaunchSpec, runtime_name: str) -> Plan:
        plan = super().build_plan(spec, runtime_name)
        directory = self._model_dir(spec)

        # nombres servidos en la API (compatibles con gufo-stack / OpenCode)
        served = [f"gufo/{spec.model}", "local"]
        extra = list(plan.command)
        # flags que gufo-stack anadia automaticamente
        has_speculative = "--speculative" in spec.extra_args
        # prefijo de las rutas dentro del contenedor: /models/<id>/...
        prefix = (
            f"{self.config.models_mount}/{spec.model}"
            if runtime_name in ("podman", "docker")
            else str(directory)
        )
        if not has_speculative:
            draft = _find_gguf(directory, 1)
            if draft is not None:
                extra += ["--speculative", "dflash2", "--dflash-model",
                          f"{prefix}/{draft}"]
        mmproj = _find_gguf(directory, 2)
        if mmproj is not None:
            extra += ["--mmproj", f"{prefix}/{mmproj}"]
        for name in served:
            extra += ["--served-model-name", name]
        extra += list(spec.extra_args)
        plan.command = extra
        # GUFO_MODELS_DIR: montaje en contenedor, ruta real en nativo
        # (salvo que el perfil/CLI lo fije explicitamente en spec.env)
        if "GUFO_MODELS_DIR" not in spec.env:
            plan.env["GUFO_MODELS_DIR"] = (
                self.config.models_mount
                if runtime_name in ("podman", "docker")
                else str(Path(spec.models_dir).expanduser())
            )
        return plan
