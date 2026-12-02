from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


@pytest.fixture(autouse=True)
def _isolated_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """Tests never read the real .env; only `network` tests see the real key."""
    monkeypatch.chdir(tmp_path)
    if request.node.get_closest_marker("network") is None:
        monkeypatch.delenv("MOMENTA_YOUTUBE_API_KEY", raising=False)
    for var in (
        "MOMENTA_CONFIG",
        "MOMENTA_DATA_DIR",
        "MOMENTA_DATABASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MOMENTA_ENV", "test")
