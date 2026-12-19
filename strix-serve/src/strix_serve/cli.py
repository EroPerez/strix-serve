"""Interfaz de linea de comandos (typer + rich)."""

from __future__ import annotations

import shlex
import sys
from typing import Optional

import typer

from strix_serve import __version__, output
from strix_serve.config import ConfigError, config_path, load_config
from strix_serve.doctor import has_errors, run_doctor
from strix_serve.engines import EngineError, get_engine
from strix_serve.lifecycle import (
    LifecycleError,
    build_spec,
    down,
    logs as logs_cmd,
    restart,
    status,
    up,
)
from strix_serve.runtime import RuntimeError_

app = typer.Typer(
    name="strix-serve",
    help=(
        "Levanta, detiene y alterna motores de inferencia locales "
        "(Gufo, Halogen) en AMD Strix Halo."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _guard(fn):
    """Convierte las excepciones esperadas en errores legibles."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (typer.Exit, SystemExit):
            raise
        except (LifecycleError, ConfigError, EngineError, RuntimeError_, RuntimeError) as exc:
            output.die(str(exc))
        except KeyboardInterrupt:
            output.error("interrumpido")
            raise SystemExit(130)

    return wrapper


def _load():
    try:
        return load_config()
    except ConfigError as exc:
        output.die(str(exc))


def _flatten_extra(values: list[str]) -> list[str]:
    """--extra-args admite 'a b' entre comillas o repeticiones del flag."""
    out: list[str] = []
    for value in values:
        try:
            out.extend(shlex.split(value))
        except ValueError as exc:
            output.die(f"--extra-args invalido: {exc}")
    return out


def _version_callback(value: bool) -> None:
    if value:
        output.info(f"strix-serve {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False, "--version", help="mostrar la version y salir",
        is_eager=True, callback=_version_callback,
    ),
) -> None:
    """Gestiona motores de inferencia locales en AMD Strix Halo."""


# --------------------------------------------------------------------- up
@app.command("up")
@_guard
def cmd_up(
    engine: Optional[str] = typer.Argument(
        None, help="motor: gufo | halogen (o el del perfil/defaults)"
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m", help="id del modelo o ruta al checkpoint"
    ),
    profile: Optional[str] = typer.Option(
        None, "--profile", "-p", help="perfil de config.toml (si, su motor y modelo)"
    ),
    port: Optional[int] = typer.Option(None, "--port", help="puerto del host (8080)"),
    ctx: Optional[int] = typer.Option(None, "--ctx-size", help="contexto en tokens"),
    quant: Optional[str] = typer.Option(
        None, "--quant", help="etiqueta de cuantizacion/perfil"
    ),
    extra_args: list[str] = typer.Option(
        [], "--extra-args", "-x",
        help="argumentos extra del motor (se repite; admite 'a b' entre comillas)",
    ),
    runtime: Optional[str] = typer.Option(
        None, "--runtime", help="auto | podman | docker | native"
    ),
    host: Optional[str] = typer.Option(None, "--host", help="direccion a publicar"),
    npu: Optional[bool] = typer.Option(
        None, "--npu/--no-npu", help="usar la NPU XDNA (halogen)"
    ),
    health_timeout: Optional[int] = typer.Option(
        None, "--health-timeout", help="segundos maximos de espera del healthcheck"
    ),
    force: bool = typer.Option(
        False, "--force", help="detener ocupantes de la GPU/puerto sin preguntar"
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="asumir si a las preguntas"),
    no_doctor: bool = typer.Option(
        False, "--no-doctor", help="omitir las comprobaciones previas"
    ),
) -> None:
    """Arrancar un motor (up gufo|halogen --model ... | --profile ...)."""
    cfg = _load()
    if runtime and runtime not in ("auto", "podman", "docker", "native"):
        output.die(f"runtime invalido: {runtime} (auto|podman|docker|native)")
    spec = build_spec(
        cfg,
        engine=engine,
        model=model,
        profile=profile,
        port=port,
        ctx=ctx,
        quant=quant,
        extra_args=_flatten_extra(extra_args),
        runtime=runtime,
        host=host,
        npu=npu,
        health_timeout=health_timeout,
    )
    code = up(cfg, spec, force=force, assume_yes=yes, no_doctor=no_doctor)
    raise typer.Exit(code)


# ------------------------------------------------------------------- down
@app.command("down")
@_guard
def cmd_down(
    stop_timeout: Optional[int] = typer.Option(
        None, "--timeout", help="segundos de gracia antes de matar el proceso"
    ),
) -> None:
    """Detener la instancia activa y liberar la memoria."""
    cfg = _load()
    code = down(cfg, stop_timeout=stop_timeout)
    raise typer.Exit(code)


# --------------------------------------------------------------- restart
@app.command("restart")
@_guard
def cmd_restart(
    force: bool = typer.Option(False, "--force", help="sin confirmaciones"),
    yes: bool = typer.Option(False, "--yes", "-y", help="asumir si a las preguntas"),
    no_doctor: bool = typer.Option(False, "--no-doctor", help="omitir el doctor"),
) -> None:
    """Reiniciar la instancia activa con la misma configuracion."""
    cfg = _load()
    code = restart(cfg, force=force, assume_yes=yes, no_doctor=no_doctor)
    raise typer.Exit(code)


# --------------------------------------------------------------- status
@app.command("status")
@_guard
def cmd_status() -> None:
    """Ver motor activo, endpoint, healthcheck y memoria unificada."""
    cfg = _load()
    code = status(cfg)
    raise typer.Exit(code)


# ----------------------------------------------------------------- logs
@app.command("logs")
@_guard
def cmd_logs(
    follow: bool = typer.Option(False, "--follow", "-f", help="seguir en vivo"),
    tail: int = typer.Option(100, "--tail", help="lineas finales a mostrar"),
    which: Optional[str] = typer.Argument(
        None, help="contenedor alternativo (p. ej. stack-gufo, stack-litellm)"
    ),
) -> None:
    """Ver los logs de la instancia activa (o de otro contenedor)."""
    cfg = _load()
    code = logs_cmd(cfg, follow=follow, tail=tail, which=which or "")
    raise typer.Exit(code)


# --------------------------------------------------------------- doctor
@app.command("doctor")
@_guard
def cmd_doctor(
    engine: Optional[str] = typer.Argument(None, help="motor a validar"),
    profile: Optional[str] = typer.Option(
        None, "--profile", "-p", help="validar como si fuera ese perfil"
    ),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="modelo a validar"),
    port: Optional[int] = typer.Option(None, "--port", help="puerto a validar"),
    runtime: Optional[str] = typer.Option(None, "--runtime", help="runtime a validar"),
    npu: Optional[bool] = typer.Option(
        None, "--npu/--no-npu", help="comprobar tambien la NPU"
    ),
) -> None:
    """Comprobaciones de Strix Halo: GPU, NPU, memoria, runtime y puerto."""
    cfg = _load()
    prof = cfg.profiles.get(profile) if profile else None
    if profile and prof is None:
        known = ", ".join(sorted(cfg.profiles)) or "(ninguno)"
        output.die(f"perfil '{profile}' no existe; disponibles: {known}")
    use_npu = npu if npu is not None else (prof.npu if prof else cfg.defaults.npu)

    engine_name = engine or (prof.engine if prof else None) or cfg.defaults.engine
    if engine_name not in cfg.engines:
        known = ", ".join(sorted(cfg.engines))
        output.die(f"motor '{engine_name}' desconocido (disponibles: {known})")
    engine_cfg = cfg.engines[engine_name]

    spec = build_spec(
        cfg,
        engine=engine_name,
        model=model or (prof.model if prof else "__doctor__"),
        profile=profile,
        port=port,
        runtime=runtime,
        npu=use_npu,
        require_model=False,
    )
    need = 0
    if (model or prof) and spec.model != "__doctor__":
        try:
            need = get_engine(engine_cfg).estimate_bytes(spec)
        except EngineError:
            need = 0

    checks = run_doctor(engine_cfg, spec, need_bytes=need, npu=use_npu)
    output.print_checks(checks)
    output.info(f"config: {cfg.path}")
    if has_errors(checks):
        output.error("hay errores: arrancar fallaria")
        raise typer.Exit(1)
    output.ok("todo listo para arrancar")
    raise typer.Exit(0)


# ------------------------------------------------------------- profiles
@app.command("profiles")
@_guard
def cmd_profiles() -> None:
    """Listar los perfiles declarados en el config.toml."""
    from rich.table import Table

    cfg = _load()
    if not cfg.profiles:
        output.info(f"sin perfiles en {cfg.path}")
        from rich.markup import escape

        output.console.print(
            escape(
                "Ejemplo:\n"
                "  [profiles.qwen-coder]\n"
                '  engine = "gufo"\n'
                '  model = "qwen4-35b-a3b-q4"\n'
                "  ctx = 32768"
            )
        )
        raise typer.Exit(0)
    table = Table(title=f"perfiles ({cfg.path})")
    table.add_column("nombre", style="bold")
    table.add_column("motor")
    table.add_column("modelo")
    table.add_column("ctx", justify="right")
    table.add_column("puerto", justify="right")
    table.add_column("NPU")
    for profile in cfg.profiles.values():
        table.add_row(
            profile.name, profile.engine, profile.model, str(profile.ctx),
            str(profile.port), "si" if profile.npu else "no",
        )
    output.console.print(table)
    raise typer.Exit(0)


# ---------------------------------------------------------------- models
@app.command("models")
@_guard
def cmd_models(
    engine: Optional[str] = typer.Argument(
        None, help="motor a listar: gufo | halogen (por defecto, todos)"
    ),
) -> None:
    """Listar los modelos disponibles en disco de cada motor."""
    from pathlib import Path

    cfg = _load()
    if engine and engine not in cfg.engines:
        known = ", ".join(sorted(cfg.engines))
        output.die(f"motor '{engine}' desconocido (disponibles: {known})")
    found = 0
    for name, engine_cfg in cfg.engines.items():
        if engine and name != engine:
            continue
        directory = Path(
            engine_cfg.models_dir or cfg.defaults.models_dir
        ).expanduser()
        entries = get_engine(engine_cfg).list_models(directory)
        if entries:
            output.info(f"{name}: {directory}")
            output.console.print(output.models_table(f"modelos de {name}", entries))
            found += len(entries)
        else:
            output.info(f"{name}: sin modelos en {directory}")
    if not found:
        output.info("ningun modelo encontrado")
    raise typer.Exit(0)


def main() -> None:
    try:
        app()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        output.error("interrumpido")
        sys.exit(130)


if __name__ == "__main__":
    main()
