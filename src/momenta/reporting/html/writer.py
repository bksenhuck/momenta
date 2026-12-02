"""HTML report (the main one): self-contained, no external dependencies."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from jinja2 import Environment, PackageLoader

from momenta.aggregation.ranker import LABELS
from momenta.analysis.common import format_seconds
from momenta.compilation import Compilation, Tier
from momenta.core.models import AnalysisResult, Criterion, ReplayHeatmap, SemanticCluster


def _env() -> Environment:
    env = Environment(
        loader=PackageLoader("momenta.reporting.html", "templates"),
        # Always escape: comments and titles come from YouTube users.
        # (select_autoescape(["html"]) does not recognize the ".html.j2" extension.)
        autoescape=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["ts"] = format_seconds
    env.filters["pct"] = lambda v: f"{v * 100:.0f}%"
    env.filters["pct1"] = lambda v: "—" if v is None else f"{v * 100:.1f}%"
    env.filters["thousands"] = lambda v: "—" if v is None else f"{round(v):,}"
    env.filters["minutes"] = lambda v: f"{v / 60:.1f} min"
    env.globals.update(
        Criterion=Criterion,
        LABELS=LABELS,
        Tier=Tier,
        curve_path=curve_path,
        SemanticCluster=SemanticCluster,
        isinstance=isinstance,
    )
    return env


def heatmap_path(result: AnalysisResult, width: int = 1000, height: int = 60) -> str | None:
    """SVG polyline of the Most Replayed curve (x axis = video time)."""
    return curve_path(result.heatmap, result.video.duration_seconds, width, height)


def curve_path(
    heatmap: ReplayHeatmap | None, duration: float, width: int = 1000, height: int = 60
) -> str | None:
    if heatmap is None or not heatmap.points:
        return None
    dur = max(duration, 1)
    pts = []
    for p in heatmap.points:
        x = ((p.start + p.end) / 2) / dur * width
        y = height - p.intensity * (height - 4) - 2
        pts.append(f"{x:.1f},{y:.1f}")
    return f"0,{height} " + " ".join(pts) + f" {width},{height}"


def render_video(result: AnalysisResult) -> str:
    return (
        _env()
        .get_template("video.html.j2")
        .render(
            r=result, heatmap=heatmap_path(result), duration=max(result.video.duration_seconds, 1)
        )
    )


def write_html(result: AnalysisResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_video(result), encoding="utf-8")
    return path


def write_index(
    results: list[AnalysisResult],
    path: Path,
    title: str,
    links: dict[str, str] | None = None,
) -> Path:
    """A channel's index; ``links`` maps video_id -> relative path of its report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    links = links or {r.video.id: f"{r.video.id}.html" for r in results}
    html = _env().get_template("index.html.j2").render(results=results, title=title, links=links)
    path.write_text(html, encoding="utf-8")
    return path


def write_channels_index(
    channels: Sequence[object], path: Path, compilations: Sequence[object] = ()
) -> Path:
    """Root index: one card per channel (``ChannelSummary``) and per compilation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    html = (
        _env().get_template("channels.html.j2").render(channels=channels, compilations=compilations)
    )
    path.write_text(html, encoding="utf-8")
    return path


def write_compilation_html(compilation: Compilation, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    html = _env().get_template("compilation.html.j2").render(c=compilation)
    path.write_text(html, encoding="utf-8")
    return path
