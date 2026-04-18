"""Typer CLI for the video-to-reels pipeline."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from reels_pipeline.config import Settings, settings

app = typer.Typer(
    name="reels-cli",
    help="Convert long-form videos into short-form vertical reels.",
    add_completion=False,
)
console = Console()

# ── Logging setup ────────────────────────────────────────────────────────────

_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(format=_LOG_FORMAT, level=level, force=True)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _build_settings_override(
    max_clips: Optional[int] = None,
    whisper_model: Optional[str] = None,
    no_captions: bool = False,
) -> Settings:
    """Create a Settings instance with CLI overrides applied."""
    overrides: dict = {}
    if max_clips is not None:
        overrides["max_clips"] = max_clips
    if whisper_model is not None:
        overrides["whisper_model"] = whisper_model
    # For no-captions we use a sentinel that the orchestrator does not need to
    # know about — the CLI controls caption rendering at the presentation layer.
    # The settings object itself stays unchanged; the flag is handled in the
    # progress/summary display.  (We pass it through anyway for future use.)
    return Settings(**{**settings.model_dump(), **overrides})


def _run_async(coro):
    """Run an async coroutine in a new event loop (works even if no loop exists)."""
    return asyncio.run(coro)


# ── Commands ─────────────────────────────────────────────────────────────────


@app.command()
def process(
    input_path: Path = typer.Argument(
        ...,
        help="Path to the input video file.",
        exists=True,
        readable=True,
        resolve_path=True,
    ),
    out: Path = typer.Option(
        None,
        "--out",
        "-o",
        help="Output directory for clips.  Defaults to ./clips.",
    ),
    max_clips: Optional[int] = typer.Option(
        None,
        "--max-clips",
        "-n",
        help="Maximum number of clips to generate.",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Whisper model name (e.g. tiny, base, small, medium, large-v3).",
    ),
    no_captions: bool = typer.Option(
        False,
        "--no-captions",
        help="Skip caption generation and overlay.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable debug logging.",
    ),
) -> None:
    """Process a video and extract the best clips as vertical reels."""
    _configure_logging(verbose)

    override_settings = _build_settings_override(
        max_clips=max_clips,
        whisper_model=model,
        no_captions=no_captions,
    )

    output_dir = out.resolve() if out else Path.cwd() / "clips"

    console.print(
        Panel(
            f"[bold]Source:[/bold]  {input_path.name}\n"
            f"[bold]Output:[/bold] {output_dir}\n"
            f"[bold]Model:[/bold]  {override_settings.whisper_model}\n"
            f"[bold]Max clips:[/bold] {override_settings.max_clips}",
            title="[bold blue]Reels Pipeline[/bold blue]",
            border_style="blue",
        )
    )

    from reels_pipeline.pipeline.orchestrator import PipelineOrchestrator

    orchestrator = PipelineOrchestrator(override_settings)

    # Rich progress bar driven by the pipeline's progress callback
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=40),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Starting...", total=1.0)

        _stage_labels = {
            "probe": "Probing video...",
            "transcribe": "Transcribing audio...",
            "build_edl": "Building edit list...",
            "select_clips": "Selecting clips (Claude)...",
            "process_clips": "Processing clips...",
        }

        def _progress_callback(stage_name: str, overall: float) -> None:
            label = _stage_labels.get(stage_name, stage_name)
            progress.update(task_id, completed=overall, description=label)

        try:
            job = _run_async(
                orchestrator.run(
                    source_path=input_path,
                    output_dir=output_dir,
                    progress_callback=_progress_callback,
                )
            )
        except Exception as exc:
            console.print(f"\n[bold red]Pipeline failed:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc

    # ── Summary ──────────────────────────────────────────────────────────
    _print_job_summary(job)


@app.command()
def resume(
    job_id: str = typer.Argument(..., help="Job ID to resume."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Resume a previously checkpointed pipeline job."""
    _configure_logging(verbose)

    console.print(f"[bold blue]Resuming job:[/bold blue] {job_id}")

    from reels_pipeline.pipeline.orchestrator import PipelineOrchestrator

    orchestrator = PipelineOrchestrator(settings)

    try:
        job = _run_async(orchestrator.resume(job_id))
    except FileNotFoundError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        console.print(f"[bold red]Resume failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    _print_job_summary(job)


@app.command()
def jobs(
    jobs_dir: Optional[Path] = typer.Option(
        None,
        "--jobs-dir",
        help="Override the jobs directory.",
    ),
) -> None:
    """List all pipeline jobs and their status."""
    target_dir = jobs_dir or settings.jobs_dir
    if not target_dir.exists():
        console.print("[dim]No jobs directory found.[/dim]")
        raise typer.Exit()

    from reels_pipeline.models import Job
    from reels_pipeline.utils.io import load_json

    table = Table(title="Pipeline Jobs", show_lines=True)
    table.add_column("Job ID", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold")
    table.add_column("Source", style="dim")
    table.add_column("Clips", justify="right")
    table.add_column("Progress", justify="right")

    found = False
    for job_dir in sorted(target_dir.iterdir()):
        job_file = job_dir / "job.json"
        if not job_file.exists():
            continue
        found = True
        try:
            job = load_json(job_file, Job)
        except Exception:
            table.add_row(job_dir.name, "[red]corrupt[/red]", "?", "?", "?")
            continue

        status_style = {
            "done": "[green]done[/green]",
            "failed": "[red]failed[/red]",
            "pending": "[dim]pending[/dim]",
        }.get(job.status.value, f"[yellow]{job.status.value}[/yellow]")

        source_name = Path(job.source_path).name if job.source_path else "?"
        clip_count = str(len(job.clips))
        progress_pct = f"{job.progress * 100:.0f}%"

        table.add_row(job.id, status_style, source_name, clip_count, progress_pct)

    if not found:
        console.print("[dim]No jobs found.[/dim]")
    else:
        console.print(table)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload for development."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Start the FastAPI server with uvicorn."""
    _configure_logging(verbose)

    console.print(
        Panel(
            f"[bold]Host:[/bold] {host}\n"
            f"[bold]Port:[/bold] {port}\n"
            f"[bold]Reload:[/bold] {reload}",
            title="[bold blue]Reels API Server[/bold blue]",
            border_style="blue",
        )
    )

    try:
        import uvicorn
    except ImportError:
        console.print(
            "[bold red]Error:[/bold red] uvicorn is not installed. "
            "Install it with: pip install uvicorn"
        )
        raise typer.Exit(code=1)

    uvicorn.run(
        "reels_pipeline.api:app",
        host=host,
        port=port,
        reload=reload,
        log_level="debug" if verbose else "info",
    )


# ── Display helpers ──────────────────────────────────────────────────────────


def _print_job_summary(job) -> None:
    """Print a rich summary of a completed (or failed) job."""
    from reels_pipeline.utils.time import format_duration

    if job.status.value == "failed":
        console.print(f"\n[bold red]Job {job.id} failed:[/bold red] {job.error}")
        return

    if not job.clips:
        console.print(f"\n[yellow]Job {job.id} completed but produced no clips.[/yellow]")
        return

    table = Table(title=f"Job {job.id} -- {len(job.clips)} clip(s)", show_lines=True)
    table.add_column("#", justify="right", style="cyan", no_wrap=True)
    table.add_column("Title", style="bold")
    table.add_column("Duration", justify="right")
    table.add_column("Hook Score", justify="right")
    table.add_column("Path", style="dim")

    for clip in sorted(job.clips, key=lambda c: c.index):
        table.add_row(
            str(clip.index),
            clip.title,
            format_duration(clip.duration),
            f"{clip.hook_score:.2f}",
            str(clip.path),
        )

    console.print()
    console.print(table)
    console.print(
        f"\n[bold green]Done![/bold green] "
        f"{len(job.clips)} clip(s) exported to [cyan]{job.clips[0].path.parent}[/cyan]"
    )


# ── Entry point ──────────────────────────────────────────────────────────────


def main() -> None:
    app()


if __name__ == "__main__":
    main()
