"""Salida con rich: tablas, avisos y errores coherentes en toda la CLI."""

from __future__ import annotations

import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from strix_serve.memory import fmt_bytes
from strix_serve.models import Check, Level, ModelEntry

console = Console()
err_console = Console(stderr=True)


def info(msg: str) -> None:
    console.print(msg)


def step(msg: str) -> None:
    console.print(f"[bold cyan]>[/bold cyan] {msg}")


def ok(msg: str) -> None:
    console.print(f"[green]ok[/green] {msg}")


def warn(msg: str) -> None:
    err_console.print(f"[yellow]aviso[/yellow] {msg}")


def error(msg: str) -> None:
    err_console.print(f"[red]error[/red] {msg}")


def die(msg: str, code: int = 1) -> None:
    error(msg)
    raise SystemExit(code)


def endpoint_panel(url: str, engine: str, model: str) -> None:
    console.print(
        Panel.fit(
            f"[bold]{url}[/bold]\n"
            f"motor: [cyan]{engine}[/cyan]  modelo: [cyan]{model}[/cyan]",
            title="API OpenAI disponible",
            border_style="green",
        )
    )


def checks_table(checks: list[Check]) -> Table:
    style_for = {
        Level.OK: ("green", "ok"),
        Level.WARN: ("yellow", "aviso"),
        Level.ERROR: ("red", "ERROR"),
    }
    table = Table(title="doctor: comprobaciones de Strix Halo", show_lines=False)
    table.add_column("Estado", justify="center")
    table.add_column("Comprobacion", style="bold")
    table.add_column("Detalle")
    for check in checks:
        color, label = style_for[check.level]
        table.add_row(f"[{color}]{label}[/{color}]", check.name, check.detail)
    return table


def print_checks(checks: list[Check]) -> None:
    console.print(checks_table(checks))


def models_table(title: str, entries: list[ModelEntry]) -> Table:
    table = Table(title=title)
    table.add_column("modelo", style="bold")
    table.add_column("tamano", justify="right")
    table.add_column("notas", style="dim")
    for entry in entries:
        table.add_row(entry.name, fmt_bytes(entry.size_bytes), entry.detail)
    return table


def memory_table(rows: list[tuple[str, str]]) -> Table:
    table = Table(title="memoria unificada / GTT", show_header=False)
    table.add_column("clave", style="cyan")
    table.add_column("valor")
    for key, value in rows:
        table.add_row(key, value)
    return table


def flush() -> None:
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except (BrokenPipeError, ValueError):
        pass
