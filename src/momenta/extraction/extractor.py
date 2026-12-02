"""Per-video extraction: runs the steps in order and saves each result.

For every step:

1. **external** step with a saved file -> reuse the file (the source is not
   contacted) unless ``--refresh`` is set or the file is stale;
2. **derived** step with a saved file and the same fingerprint -> reuse the file
   unless ``--force`` is set;
3. otherwise compute it, save it to ``data/videos/<id>/<step>.json`` and record
   the run in the history (SQLite ``stage_runs``).

Failures stay inside the step: a failing criterion becomes ``failed`` (weights
are redistributed); a failing external source falls back to its saved file, if
any. Only a missing/removed video aborts the extraction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pydantic import BaseModel

from momenta.core.exceptions import ResourceNotFoundError
from momenta.core.models import AnalysisResult, CriterionResult, CriterionStatus, Video
from momenta.extraction.steps import (
    STEP_TYPES,
    CriterionStep,
    ExtractionState,
    SkipStep,
    Step,
)
from momenta.infrastructure.logging import get_logger, log_context

if TYPE_CHECKING:
    from momenta.pipeline.context import PipelineContext

log = get_logger(__name__)


@dataclass
class VideoReport:
    video_id: str
    completed: list[str] = field(default_factory=list)  # computed in this run
    cached: list[str] = field(default_factory=list)  # read from saved files
    failed: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Saved:
    """A step's saved file, if any, and the fingerprint it was saved with."""

    result: BaseModel | None
    fingerprint: str | None
    stale: bool = False


class VideoExtractor:
    def __init__(self, ctx: PipelineContext) -> None:
        self.ctx = ctx
        self.store = ctx.store
        self.steps: list[Step] = [t(ctx) for t in STEP_TYPES]
        self._by_name = {s.name: s for s in self.steps}

    def step(self, name: str) -> Step:
        return self._by_name[name]

    def dependencies(self, name: str) -> set[str]:
        """``name`` plus everything it depends on (transitively); always includes metadata."""
        out, stack = {"metadata", name}, [name]
        while stack:
            for req in self._by_name[stack.pop()].requires:
                if req not in out:
                    out.add(req)
                    stack.append(req)
        return out

    def extract(
        self, video: Video, *, until: str | None = None, offline: bool = False
    ) -> tuple[AnalysisResult | None, VideoReport, ExtractionState]:
        """Run the steps needed for ``until`` (all of them when ``None``).

        ``offline=True``: external steps only read saved files - they never call
        YouTube nor transcribe (used by the single-criterion commands).
        """
        if until is not None and until not in self._by_name:
            raise ValueError(f"unknown step: {until}")
        needed = self.dependencies(until) if until else set(self._by_name)
        state = ExtractionState(video)
        report = VideoReport(video.id)
        with log_context(video_id=video.id):
            for step in (s for s in self.steps if s.name in needed):
                try:
                    self._run(step, state, report, offline=offline)
                except ResourceNotFoundError as exc:
                    report.failed[step.name] = str(exc)
                    report.warnings = state.warnings
                    log.error("video unavailable; extraction aborted")
                    return None, report, state
        report.warnings = state.warnings
        result = state.get("moments")
        return (result if isinstance(result, AnalysisResult) else None), report, state

    # ------------------------------------------------------------------ one step

    def _run(
        self, step: Step, state: ExtractionState, report: VideoReport, *, offline: bool
    ) -> None:
        with log_context(stage=step.name):
            saved = self._saved(step, state.video.id)
            fp = saved.fingerprint if step.external else step.fingerprint(state)
            if saved.result is not None and self._reusable(step, saved, fp, offline=offline):
                self._reuse(step, state, report, saved.result, fp)
                return
            if step.external and offline:  # no saved file and not allowed to fetch
                self._use(step, state, None, report)
                return
            self._compute(step, state, report, saved, fp)

    def _saved(self, step: Step, video_id: str) -> _Saved:
        info = self.store.info(video_id, step.name)
        if info is None:
            return _Saved(None, None)
        result = self.store.read(video_id, step.name, step.model)
        if result is None:
            return _Saved(None, None)
        return _Saved(result, info.fingerprint, stale=step.is_stale(info))

    def _reusable(self, step: Step, saved: _Saved, fp: str | None, *, offline: bool) -> bool:
        if step.external:
            return offline or not (step.refresh() or saved.stale)
        return saved.fingerprint == fp and not self.ctx.options.force

    def _compute(
        self,
        step: Step,
        state: ExtractionState,
        report: VideoReport,
        saved: _Saved,
        fp: str | None,
    ) -> None:
        vid, runs = state.video.id, self.ctx.repo
        run_id = runs.start_run(vid, step.name, fp)
        t0 = time.perf_counter()
        try:
            result = step.compute(state)
        except SkipStep as exc:
            runs.finish_run(run_id, "skipped", error=exc.reason)
            if exc.warn:
                state.warnings.append(exc.reason)
            self._use(step, state, saved.result if step.external else None, report)
            return
        except ResourceNotFoundError as exc:
            runs.finish_run(run_id, "failed", error=str(exc))
            raise
        except Exception as exc:  # failures are isolated per step
            runs.finish_run(run_id, "failed", error=f"{type(exc).__name__}: {exc}"[:2000])
            self._fail(step, state, report, saved, exc)
            return

        out_fp = step.output_fingerprint(result) if step.external else fp
        if step.should_save(result):
            self.store.write(
                vid, step.name, result, version=step.version(), fingerprint=out_fp or ""
            )
        records = step.count(result)
        runs.finish_run(run_id, "done", records)
        report.completed.append(step.name)
        self._use(step, state, result, report)
        log.info(
            "step completed",
            extra={"duration_s": round(time.perf_counter() - t0, 2), "records": records},
        )

    def _fail(
        self,
        step: Step,
        state: ExtractionState,
        report: VideoReport,
        saved: _Saved,
        exc: Exception,
    ) -> None:
        log.error("step failed", extra={"error": str(exc)[:300]})
        report.failed[step.name] = str(exc)[:300]
        if isinstance(step, CriterionStep):
            failed = step.failed(state.video.id, exc)
            state.warnings.append(f"criterion {failed.criterion.value} failed: {exc}")
            self._use(step, state, failed, report)
        elif step.external and saved.result is not None:
            log.warning("falling back to the previously saved result")
            self._use(step, state, saved.result, report)
        else:
            if step.external:
                state.warnings.append(f"{step.name} failed: {exc}"[:300])
            self._use(step, state, None, report)

    def _reuse(
        self,
        step: Step,
        state: ExtractionState,
        report: VideoReport,
        saved: BaseModel,
        fp: str | None,
    ) -> None:
        run_id = self.ctx.repo.start_run(state.video.id, step.name, fp)
        self.ctx.repo.finish_run(run_id, "skipped", step.count(saved))
        report.cached.append(step.name)
        log.debug("reusing saved result")
        self._use(step, state, saved, report)

    @staticmethod
    def _use(
        step: Step, state: ExtractionState, result: BaseModel | None, report: VideoReport
    ) -> None:
        state.outputs[step.name] = result
        state.fingerprints[step.name] = step.output_fingerprint(result)
        if result is None:
            step.on_missing(state)
            return
        step.on_result(state, result)
        if isinstance(result, CriterionResult) and result.status is CriterionStatus.FAILED:
            report.failed[step.name] = result.reason or "error"
