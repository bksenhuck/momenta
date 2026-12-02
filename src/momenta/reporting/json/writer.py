"""JSON report: full serialization of ``AnalysisResult`` (all evidence)."""

from __future__ import annotations

from pathlib import Path

from momenta.compilation import Compilation
from momenta.core.models import AnalysisResult


def write_json(result: AnalysisResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return path


def read_json(path: Path) -> AnalysisResult:
    return AnalysisResult.model_validate_json(path.read_text(encoding="utf-8"))


def write_compilation_json(compilation: Compilation, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(compilation.model_dump_json(indent=2), encoding="utf-8")
    return path


def read_compilation_json(path: Path) -> Compilation:
    return Compilation.model_validate_json(path.read_text(encoding="utf-8"))
