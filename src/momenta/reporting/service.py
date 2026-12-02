"""Writes the reports in the configured formats.

Output layout (grouped by channel, one folder per episode)::

    <reports_dir>/
      index.html                                   all channels
      <channel-slug>_<channel_id>/
        channel.json                               channel id and name
        index.html                                 the channel's episodes
        moments.csv                                moments of every episode
        episodes/
          <YYYY-MM-DD>_<title-slug>_<video_id>/
            report.html · report.json · moments.csv
      consolidated/
        <name>/                                    best moments across N episodes
          report.html · report.json · moments.csv

Indexes are **cumulative**: analyzing a new episode does not drop the others from
the channel index (previous episodes are re-read from each folder's ``report.json``).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from momenta.compilation import Compilation
from momenta.core.models import AnalysisResult, Video
from momenta.reporting.config import ReportFormat
from momenta.reporting.csv.writer import write_compilation_csv, write_csv
from momenta.reporting.html.writer import (
    write_channels_index,
    write_compilation_html,
    write_html,
    write_index,
)
from momenta.reporting.json.writer import (
    read_compilation_json,
    read_json,
    write_compilation_json,
    write_json,
)

EPISODES_DIR = "episodes"
CONSOLIDATED_DIR = "consolidated"
CHANNEL_META = "channel.json"


def slugify(text: str, max_len: int = 50) -> str:
    t = unicodedata.normalize("NFKD", text)
    t = t.encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z0-9]+", "-", t).strip("-")
    return t[:max_len].rstrip("-") or "untitled"


def episode_dirname(video: Video) -> str:
    return f"{video.published_at:%Y-%m-%d}_{slugify(video.title)}_{video.id}"


def channel_dirname(channel_id: str, title: str | None) -> str:
    return f"{slugify(title)}_{channel_id}" if title else channel_id


@dataclass(frozen=True, slots=True)
class CompilationSummary:
    name: str
    path: str  # relative to the reports root
    episodes: int
    moments: int
    selected_seconds: float
    generated_at: str


@dataclass(frozen=True, slots=True)
class ChannelSummary:
    title: str
    dirname: str
    episodes: int
    moments: int


class ReportService:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def channel_dir(self, channel_id: str, title: str | None = None) -> Path:
        # reuse the channel's existing folder (its name may have changed)
        for d in self.output_dir.glob(f"*{channel_id}"):
            if d.is_dir() and (d.name == channel_id or d.name.endswith(f"_{channel_id}")):
                return d
        return self.output_dir / channel_dirname(channel_id, title)

    def write(
        self,
        results: list[AnalysisResult],
        formats: Sequence[ReportFormat],
        channel_titles: Mapping[str, str] | None = None,
    ) -> list[Path]:
        titles = dict(channel_titles or {})
        by_channel: dict[str, list[AnalysisResult]] = defaultdict(list)
        for r in results:
            by_channel[r.video.channel_id].append(r)

        out: list[Path] = []
        for channel_id, items in by_channel.items():
            out += self._write_channel(channel_id, titles.get(channel_id), items, formats)
        if results and "html" in formats:
            out.append(self._write_root_index())
        return out

    def write_compilation(
        self, compilation: Compilation, formats: Sequence[ReportFormat]
    ) -> list[Path]:
        """Cross-episode report in ``consolidated/<name>/`` (JSON always written)."""
        cdir = self.output_dir / CONSOLIDATED_DIR / compilation.name
        out = [write_compilation_json(compilation, cdir / "report.json")]
        if "csv" in formats:
            out.append(write_compilation_csv(compilation, cdir / "moments.csv"))
        if "html" in formats:
            out.append(write_compilation_html(compilation, cdir / "report.html"))
            out.append(self._write_root_index())
        return out

    def _write_root_index(self) -> Path:
        return write_channels_index(
            self._channels(), self.output_dir / "index.html", self._compilations()
        )

    # ------------------------------------------------------------------ channel

    def _write_channel(
        self,
        channel_id: str,
        title: str | None,
        results: list[AnalysisResult],
        formats: Sequence[ReportFormat],
    ) -> list[Path]:
        cdir = self.channel_dir(channel_id, title)
        cdir.mkdir(parents=True, exist_ok=True)
        meta = cdir / CHANNEL_META
        if title or not meta.exists():
            meta.write_text(
                json.dumps({"id": channel_id, "title": title or channel_id}, ensure_ascii=False),
                encoding="utf-8",
            )
        title = title or self._channel_title(cdir)

        out: list[Path] = []
        for r in results:
            edir = cdir / EPISODES_DIR / episode_dirname(r.video)
            # JSON is always written: it is the source of the cumulative indexes
            out.append(write_json(r, edir / "report.json"))
            if "html" in formats:
                out.append(write_html(r, edir / "report.html"))
            if "csv" in formats:
                out.append(write_csv([r], edir / "moments.csv"))

        everything = self._load_episodes(cdir)
        if "csv" in formats:
            out.append(write_csv(everything, cdir / "moments.csv"))
        if "html" in formats:
            links = {
                r.video.id: f"{EPISODES_DIR}/{episode_dirname(r.video)}/report.html"
                for r in everything
            }
            out.append(write_index(everything, cdir / "index.html", title, links))
        return out

    @staticmethod
    def _load_episodes(cdir: Path) -> list[AnalysisResult]:
        results: dict[str, AnalysisResult] = {}
        for p in sorted((cdir / EPISODES_DIR).glob("*/report.json")):
            try:
                r = read_json(p)
            except ValueError:
                continue  # report from an incompatible version: left out of the index
            results[r.video.id] = r
        return sorted(results.values(), key=lambda r: r.video.published_at, reverse=True)

    @staticmethod
    def _channel_title(cdir: Path) -> str:
        try:
            return str(json.loads((cdir / CHANNEL_META).read_text(encoding="utf-8"))["title"])
        except (OSError, ValueError, KeyError):
            return cdir.name

    def _compilations(self) -> list[CompilationSummary]:
        out = []
        for p in (self.output_dir / CONSOLIDATED_DIR).glob("*/report.json"):
            try:
                c = read_compilation_json(p)
            except ValueError:
                continue  # incompatible version: left out of the index
            out.append(
                CompilationSummary(
                    name=c.name,
                    path=f"{CONSOLIDATED_DIR}/{p.parent.name}/report.html",
                    episodes=len(c.episodes),
                    moments=sum(m.selected for m in c.moments),
                    selected_seconds=c.selected_seconds,
                    generated_at=f"{c.generated_at:%Y-%m-%d %H:%M}",
                )
            )
        return sorted(out, key=lambda c: c.generated_at, reverse=True)

    def _channels(self) -> list[ChannelSummary]:
        summaries: list[ChannelSummary] = []
        if not self.output_dir.exists():
            return summaries
        for cdir in sorted(p for p in self.output_dir.iterdir() if (p / CHANNEL_META).exists()):
            eps = self._load_episodes(cdir)
            summaries.append(
                ChannelSummary(
                    title=self._channel_title(cdir),
                    dirname=cdir.name,
                    episodes=len(eps),
                    moments=sum(len(r.moments) for r in eps),
                )
            )
        return summaries
