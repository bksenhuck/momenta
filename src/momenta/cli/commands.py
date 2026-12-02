"""CLI commands. Every pipeline step can be run on its own."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from momenta.analysis.common import format_seconds
from momenta.cli.options import (
    ChannelOpt,
    ConfigOpt,
    ForceOpt,
    LimitOpt,
    VerboseOpt,
    VideoOpt,
    build_context,
    normalize_video_id,
    require_target,
)
from momenta.compilation import Compilation, CompilationBuilder, Tier
from momenta.core.exceptions import ConfigurationError, MomentaError
from momenta.core.models import (
    AnalysisResult,
    CommentCollection,
    Criterion,
    CriterionResult,
    Video,
)
from momenta.extraction.steps import CRITERION_STEPS
from momenta.pipeline import Pipeline, PipelineContext, RunOptions
from momenta.reporting import ReportService
from momenta.reporting.config import ReportFormat

app = typer.Typer(
    name="momenta",
    help="Finds the most relevant moments of YouTube podcast episodes.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
console = Console()

OutputOpt = Annotated[
    list[str] | None,
    typer.Option("--output", "-o", help="Report format: html, json, csv or all (repeatable)."),
]


def _formats(ctx: PipelineContext, output: list[str] | None) -> list[ReportFormat]:
    if not output:
        return list(ctx.config.reporting.formats)
    if "all" in output:
        return ["html", "json", "csv"]
    bad = [o for o in output if o not in ("html", "json", "csv")]
    if bad:
        raise typer.BadParameter(f"invalid format: {', '.join(bad)}")
    chosen: list[ReportFormat] = [o for o in ("html", "json", "csv") if o in output]
    return chosen


def _ids(video_ids: list[str] | None) -> list[str] | None:
    return [normalize_video_id(v) for v in video_ids] if video_ids else None


def _videos(
    pipe: Pipeline,
    channel_id: str | None,
    video_ids: list[str] | None,
    limit: int,
    *,
    fetch_missing: bool = False,
) -> list[Video]:
    require_target(channel_id, video_ids)
    videos = pipe.resolve_videos(channel_id, _ids(video_ids), limit, fetch_missing=fetch_missing)
    if not videos:
        console.print("[yellow]No video found in local storage. Run `momenta collect` first.[/]")
        raise typer.Exit(1)
    return videos


def _channel_titles(ctx: PipelineContext, results: list[AnalysisResult]) -> dict[str, str]:
    """Name of each channel (report folder). Fetched from the API when not stored locally."""
    titles: dict[str, str] = {}
    for cid in {r.video.channel_id for r in results}:
        channel = ctx.repo.get_channel(cid)
        if channel is None:
            try:
                channel = ctx.gateway.get_channel(cid)
                ctx.repo.save_channel(channel)
            except (ConfigurationError, MomentaError):
                continue  # no key/quota: the folder uses only the channel id
        titles[cid] = channel.title
    return titles


def _write_reports(
    ctx: PipelineContext, results: list[AnalysisResult], formats: list[ReportFormat]
) -> list[Path]:
    paths = ReportService(ctx.settings.reports_dir).write(
        results, formats, _channel_titles(ctx, results)
    )
    shown = [p for p in paths if p.name in ("index.html", "report.html")]
    for p in shown or paths:
        console.print(f"  → {p}")
    return paths


TargetOpt = Annotated[
    float | None,
    typer.Option(
        "--target-minutes", "-t", min=1, help="Compilation length budget (default: config)."
    ),
]
NameOpt = Annotated[
    str | None, typer.Option("--name", help="Folder name of the cross-episode report.")
]


def _write_compilation(
    ctx: PipelineContext,
    results: list[AnalysisResult],
    formats: list[ReportFormat],
    *,
    target_minutes: float | None = None,
    name: str | None = None,
) -> Compilation:
    builder = CompilationBuilder(ctx.config.compilation)
    compilation = builder.build(
        results,
        name=name,
        target_minutes=target_minutes,
        channel_titles=_channel_titles(ctx, results),
    )
    _print_compilation(compilation)
    paths = ReportService(ctx.settings.reports_dir).write_compilation(compilation, formats)
    for p in paths:
        if p.name == "report.html" or (p.name == "report.json" and "html" not in formats):
            console.print(f"  → {p}")
    return compilation


def _print_compilation(c: Compilation) -> None:
    target = f"{c.target_seconds / 60:.0f} min" if c.target_seconds else "no limit"
    table = Table(title=f"Best moments across {len(c.episodes)} episodes (target: {target})")
    table.add_column("#", justify="right")
    table.add_column("in")
    table.add_column("episode", no_wrap=True, overflow="ellipsis", max_width=22)
    table.add_column("start")
    table.add_column("len")
    table.add_column("conc.", justify="right")
    table.add_column("est. replays", justify="right")
    table.add_column("score", justify="right")
    table.add_column("title", no_wrap=True, overflow="ellipsis", max_width=40)
    for m in c.moments[:25]:
        mark = ("★" if m.tier is Tier.HIGHLIGHT else "✓") if m.selected else "–"
        table.add_row(
            str(m.position),
            mark,
            m.video_title,
            format_seconds(m.interval.start),
            format_seconds(m.duration_seconds),
            f"{m.concentration:.1f}×" if m.concentration is not None else "—",
            f"{m.estimated_replay_views:,.0f}" if m.estimated_replay_views is not None else "—",
            f"{m.global_score:.2f}",
            m.title,
        )
    console.print(table)
    coverage = f"{c.replay_coverage:.1%}" if c.replay_coverage is not None else "—"
    console.print(
        f"  ★ replay highlight · ✓ fill · – out of budget\n"
        f"  compilation: {sum(m.selected for m in c.moments)} moments, "
        f"{c.selected_seconds / 60:.1f} min · estimated replays covered: {coverage}"
    )


def _fail(exc: Exception) -> typer.Exit:
    console.print(f"[red]Error:[/] {exc}")
    return typer.Exit(2)


def _print_criterion(result: CriterionResult, video: Video) -> None:
    title = f"{result.criterion.value} · {video.title[:60]} · {result.status.value}"
    if result.reason:
        title += f" ({result.reason})"
    table = Table(title=title, show_lines=False)
    for col in ("#", "start", "end", "score", "conf.", "evid.", "justification"):
        table.add_column(col)
    for i, c in enumerate(result.candidates[:15], 1):
        table.add_row(
            str(i),
            format_seconds(c.interval.start),
            format_seconds(c.interval.end),
            f"{c.score:.2f}",
            f"{c.confidence:.2f}",
            str(c.evidence_count),
            c.justification[:90],
        )
    console.print(table)
    diag = {k: v for k, v in result.diagnostics.items() if not isinstance(v, list | dict)}
    if diag:
        console.print("  [dim]" + ", ".join(f"{k}={v}" for k, v in diag.items()) + "[/]")


def _print_result(result: AnalysisResult) -> None:
    table = Table(title=f"{result.video.title[:80]}")
    for col in ("#", "start", "end", "score", "criteria", "title"):
        table.add_column(col)
    for m in result.moments:
        table.add_row(
            str(m.rank),
            format_seconds(m.interval.start),
            format_seconds(m.interval.end),
            f"{m.final_score:.2f}",
            ",".join(c.value[:4] for c in m.criteria_present),
            m.title[:60],
        )
    console.print(table)
    for w in result.warnings:
        console.print(f"  [yellow]⚠ {w}[/]")


# ======================================================================== full flow


@app.command()
def analyze(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    force: ForceOpt = False,
    refresh: Annotated[
        bool,
        typer.Option(
            "--refresh", help="Fetch again from YouTube: episodes, comments and Most Replayed."
        ),
    ] = False,
    skip_transcription: Annotated[
        bool, typer.Option("--skip-transcription", help="Do not create new transcripts.")
    ] = False,
    heatmap: Annotated[
        bool | None,
        typer.Option(
            "--heatmap/--skip-heatmap", help="Turn Most Replayed on/off (default: config)."
        ),
    ] = None,
    output: OutputOpt = None,
    target_minutes: TargetOpt = None,
    name: NameOpt = None,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Full pipeline: collection -> transcript -> 4 criteria -> moments -> reports.

    With two or more episodes, also writes the cross-episode report (`consolidate`).
    """
    require_target(channel_id, video_id)
    opts = RunOptions(
        force=force,
        refresh_comments=refresh,
        skip_transcription=skip_transcription,
        heatmap=heatmap,
    )
    try:
        ctx = build_context(config, verbose, opts)
        pipe = Pipeline(ctx)
        if channel_id and not video_id:
            videos = pipe.discover_channel(channel_id, limit)
        else:
            videos = pipe.resolve_videos(None, _ids(video_id), limit, fetch_missing=True)
    except (ConfigurationError, MomentaError) as exc:
        raise _fail(exc) from exc

    results: list[AnalysisResult] = []
    failures: dict[str, dict[str, str]] = {}
    for i, video in enumerate(videos, 1):
        console.rule(f"[{i}/{len(videos)}] {video.title[:70]}")
        try:
            result, report = pipe.analyze_video(video)
        except MomentaError as exc:  # an unexpected failure does not stop the other videos
            failures[video.id] = {"pipeline": str(exc)}
            continue
        if report.failed:
            failures[video.id] = report.failed
        if result is not None:
            results.append(result)
            _print_result(result)

    console.print(f"\n[green]{len(results)}/{len(videos)} episode(s) analyzed.[/]")
    formats = _formats(ctx, output)
    _write_reports(ctx, results, formats)
    if len(results) >= 2:
        console.rule("Cross-episode ranking")
        _write_compilation(ctx, results, formats, target_minutes=target_minutes, name=name)
    for vid, failed in failures.items():
        for stage, err in failed.items():
            console.print(f"  [red]✗ {vid} {stage}:[/] {err[:150]}")


# ======================================================================== single steps


@app.command()
def collect(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Fetch again from YouTube: episodes and comments.")
    ] = False,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Collect metadata and comments (with replies) via the YouTube Data API v3."""
    require_target(channel_id, video_id)
    try:
        ctx = build_context(config, verbose, RunOptions(refresh_comments=refresh))
        pipe = Pipeline(ctx)
        videos = (
            pipe.discover_channel(channel_id, limit)
            if channel_id and not video_id
            else pipe.resolve_videos(None, _ids(video_id), limit, fetch_missing=True)
        )
    except (ConfigurationError, MomentaError) as exc:
        raise _fail(exc) from exc
    for v in videos:
        c = pipe.run_until(v, "comments")
        if not isinstance(c, CommentCollection):
            console.print(f"[red]✗[/] {v.id}: comments not obtained (see `momenta status`)")
            continue
        n = 0 if c is None else len(c.comments) + sum(len(x.replies) for x in c.comments)
        status = "disabled" if c and c.comments_disabled else f"{n} comments+replies"
        console.print(f"✓ {v.id} {v.title[:60]} — {status}")
    quota = getattr(ctx.gateway, "quota", None) if "gateway" in ctx.__dict__ else None
    if quota is not None:
        console.print(f"[dim]quota used in this run: {quota.used} units[/]")


@app.command()
def transcribe(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    force: Annotated[bool, typer.Option("--force", help="Transcribe again even if saved.")] = False,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Get transcripts (provided file -> local audio/faster-whisper -> opt-in captions)."""
    ctx = build_context(config, verbose, RunOptions(retranscribe=force))
    pipe = Pipeline(ctx)
    for v in _videos(pipe, channel_id, video_id, limit):
        _, rep = pipe.analyze_video(v, until="transcript")
        t = pipe.load_transcript(v.id)
        if t is None:
            console.print(f"[yellow]–[/] {v.id}: {'; '.join(rep.warnings) or 'no transcript'}")
        else:
            console.print(
                f"✓ {v.id}: {len(t.segments)} segmentos ({t.source}, {format_seconds(t.duration)})"
            )


def _single_criterion(
    criterion: Criterion,
    channel_id: str | None,
    video_id: list[str] | None,
    limit: int,
    force: bool,
    verbose: bool,
    config: Path | None,
    heatmap: bool | None = None,
) -> None:
    ctx = build_context(config, verbose, RunOptions(force=force, heatmap=heatmap))
    pipe = Pipeline(ctx)
    for v in _videos(pipe, channel_id, video_id, limit):
        # offline: only reads saved comments/transcript/heatmap (never calls YouTube)
        result = pipe.run_until(v, CRITERION_STEPS[criterion], offline=True)
        if isinstance(result, CriterionResult):
            _print_criterion(result, v)


@app.command("analyze-timestamps")
def analyze_timestamps(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    force: ForceOpt = False,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Criterion 1: explicit timestamps in comments (local data)."""
    _single_criterion(Criterion.TIMESTAMPS, channel_id, video_id, limit, force, verbose, config)


@app.command("analyze-semantic")
def analyze_semantic(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    force: ForceOpt = False,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Criterion 2: semantic clustering + transcript matching (local data)."""
    _single_criterion(Criterion.SEMANTIC, channel_id, video_id, limit, force, verbose, config)


@app.command("analyze-engagement")
def analyze_engagement(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    force: ForceOpt = False,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Criterion 3: collective engagement over the located groups (local data)."""
    _single_criterion(Criterion.ENGAGEMENT, channel_id, video_id, limit, force, verbose, config)


@app.command("analyze-replay")
def analyze_replay(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    force: ForceOpt = False,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
    heatmap: Annotated[
        bool | None, typer.Option("--heatmap/--skip-heatmap", help="Force enable/disable.")
    ] = None,
) -> None:
    """Criterion 4: Most Replayed peaks (unofficial source; opt-in)."""
    _single_criterion(
        Criterion.REPLAY, channel_id, video_id, limit, force, verbose, config, heatmap
    )


@app.command()
def aggregate(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    force: ForceOpt = False,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
    heatmap: Annotated[bool | None, typer.Option("--heatmap/--skip-heatmap")] = None,
) -> None:
    """Combine the criteria and build the ranking (no collection, no transcription)."""
    ctx = build_context(
        config, verbose, RunOptions(force=force, skip_transcription=True, heatmap=heatmap)
    )
    pipe = Pipeline(ctx)
    for v in _videos(pipe, channel_id, video_id, limit):
        result, report = pipe.analyze_video(v, offline=True)
        if result:
            _print_result(result)
        for stage, err in report.failed.items():
            console.print(f"  [red]✗ {stage}:[/] {err[:150]}")


@app.command()
def report(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    output: OutputOpt = None,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Generate reports from the saved results."""
    ctx = build_context(config, verbose)
    pipe = Pipeline(ctx)
    results = [
        r for v in _videos(pipe, channel_id, video_id, limit) if (r := pipe.load_result(v.id))
    ]
    if not results:
        console.print("[yellow]No ranked results. Run `momenta aggregate` or `analyze`.[/]")
        raise typer.Exit(1)
    _write_reports(ctx, results, _formats(ctx, output))


@app.command()
def consolidate(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 5,
    target_minutes: TargetOpt = None,
    name: NameOpt = None,
    output: OutputOpt = None,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Best moments across episodes, from the saved results (no API calls).

    Replay highlights first (by estimated replays = views x share of the curve), then
    the best remaining moments by global score, until the duration budget is filled.
    """
    ctx = build_context(config, verbose)
    pipe = Pipeline(ctx)
    videos = _videos(pipe, channel_id, video_id, limit)
    results = [r for v in videos if (r := pipe.load_result(v.id))]
    missing = [v.id for v in videos if v.id not in {r.video.id for r in results}]
    for vid in missing:
        console.print(f"  [yellow]–[/] {vid}: not analyzed yet (run `momenta analyze`)")
    if not results:
        console.print("[yellow]No ranked results. Run `momenta analyze` first.[/]")
        raise typer.Exit(1)
    _write_compilation(
        ctx, results, _formats(ctx, output), target_minutes=target_minutes, name=name
    )


@app.command()
def status(
    channel_id: ChannelOpt = None,
    video_id: VideoOpt = None,
    limit: LimitOpt = 20,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Steps completed, skipped (saved) and failed per video."""
    ctx = build_context(config, verbose)
    pipe = Pipeline(ctx)
    videos = _videos(pipe, channel_id, video_id, limit)
    runs = ctx.repo.latest_runs([v.id for v in videos])
    table = Table(title="Latest runs")
    for col in ("video", "step", "status", "duration", "records", "when", "error"):
        table.add_column(col)
    color = {"done": "green", "skipped": "cyan", "failed": "red", "running": "yellow"}
    for r in sorted(runs, key=lambda r: (r.video_id, r.stage)):
        table.add_row(
            r.video_id,
            r.stage,
            f"[{color.get(r.status, 'white')}]{r.status}[/]",
            f"{r.duration_s:.1f}s" if r.duration_s is not None else "",
            str(r.records or ""),
            r.started_at.strftime("%d/%m %H:%M"),
            (r.error or "")[:60],
        )
    console.print(table)


@app.command()
def evaluate(
    labels: Annotated[Path, typer.Argument(help="YAML with human-labeled moments.")],
    k: Annotated[int, typer.Option("--k", help="Evaluate the top-k moments.")] = 5,
    tolerance: Annotated[float, typer.Option(help="Overlap tolerance (s).")] = 15.0,
    verbose: VerboseOpt = False,
    config: ConfigOpt = None,
) -> None:
    """Calibration: compare the ranking with human labels and ablate weights."""
    from momenta.evaluation import evaluate_labels, load_labels

    ctx = build_context(config, verbose)
    report_ = evaluate_labels(Pipeline(ctx), load_labels(labels), k=k, tolerance=tolerance)
    table = Table(title=f"Top-{k} evaluation ({report_.videos} video(s), {report_.labels} labels)")
    for col in ("weight variant", f"precision@{k}", f"recall@{k}", "hit@1"):
        table.add_column(col)
    for row in report_.rows:
        table.add_row(row.name, f"{row.precision:.2f}", f"{row.recall:.2f}", f"{row.hit_at_1:.2f}")
    console.print(table)
    for note in report_.notes:
        console.print(f"[yellow]⚠ {note}[/]")


@app.command()
def doctor(config: ConfigOpt = None) -> None:
    """Check the environment: API key, ffmpeg, GPU and optional dependencies."""
    import importlib.util
    import shutil

    ctx = build_context(config, False)
    checks: list[tuple[str, bool, str]] = []
    key = ctx.settings.youtube_api_key
    checks.append(
        ("MOMENTA_YOUTUBE_API_KEY", bool(key and key.get_secret_value()), "required for collection")
    )
    checks.append(("ffmpeg", shutil.which("ffmpeg") is not None, "required to transcribe audio"))
    for mod, purpose in (
        ("sentence_transformers", "semantic analysis"),
        ("sklearn", "clustering"),
        ("faster_whisper", "local transcription"),
        ("yt_dlp", "Most Replayed / captions (opt-in)"),
    ):
        checks.append((mod, importlib.util.find_spec(mod) is not None, purpose))
    try:
        import torch

        gpu = torch.cuda.is_available()
        checks.append(("GPU CUDA (torch)", gpu, torch.cuda.get_device_name(0) if gpu else "CPU"))
    except ImportError:
        checks.append(("GPU CUDA (torch)", False, "torch ausente"))
    try:
        ctx.db  # noqa: B018 - applies migrations
        checks.append(("database", True, ctx.settings.resolved_database_url))
    except Exception as exc:
        checks.append(("database", False, str(exc)[:80]))
    cfg = ctx.config
    checks.append(("replay.enabled", cfg.replay.enabled, "unofficial source (opt-in)"))
    checks.append(
        (
            "public captions",
            cfg.transcription.enable_youtube_captions,
            "unofficial source (opt-in)",
        )
    )
    for name, ok, detail in checks:
        console.print(f"{'[green]✓' if ok else '[yellow]–'}[/] {name}: [dim]{detail}[/]")
