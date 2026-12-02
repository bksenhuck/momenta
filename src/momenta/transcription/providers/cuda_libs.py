"""Preload CUDA 12 libraries shipped via pip (nvidia-cublas-cu12, nvidia-cudnn-cu12).

Why (see docs/experiments/02-faster-whisper-gpu.md): CTranslate2 (the
faster-whisper backend) is built against CUDA 12 and looks up ``libcublas.so.12`` and
``libcudnn*.so.9`` via ``dlopen``. When torch only installs CUDA 13
libraries, or the system has no CUDA 12, loading fails. Loading the pip packages'
libraries with ``RTLD_GLOBAL`` before using the model fixes this without
``LD_LIBRARY_PATH`` or a system-wide install.

Harmless when the packages are not installed (returns an empty list).
"""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path

_LOADED: list[str] = []

# Order matters: dependencies before dependents.
_LIB_PATTERNS = (
    ("nvidia.cublas", ("libcublasLt.so.12", "libcublas.so.12")),
    (
        "nvidia.cudnn",
        (
            "libcudnn_graph.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
            "libcudnn_heuristic.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_adv.so.9",
            "libcudnn.so.9",
        ),
    ),
)


def _package_lib_dir(package: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(package)
    except ModuleNotFoundError:
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    lib = Path(next(iter(spec.submodule_search_locations))) / "lib"
    return lib if lib.is_dir() else None


def preload_cuda12_libraries() -> list[str]:
    """Carrega as bibliotecas encontradas; idempotente. Retorna as carregadas."""
    if _LOADED:
        return list(_LOADED)
    for package, names in _LIB_PATTERNS:
        lib_dir = _package_lib_dir(package)
        if lib_dir is None:
            continue
        for name in names:
            path = lib_dir / name
            if path.exists():
                try:
                    ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                    _LOADED.append(name)
                except OSError:
                    continue
    return list(_LOADED)
