"""Storage: SQLite index/run history (Alembic migrations) and per-step JSON files."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import inspect

import factories as f
from momenta.core.models import Channel, CommentCollection, Criterion, CriterionResult, Transcript
from momenta.extraction.store import VideoStore
from momenta.storage import Database, SqlRepository


@pytest.fixture
def repo(tmp_path: Path) -> SqlRepository:
    db = Database(f"sqlite:///{tmp_path / 'test.sqlite'}")
    db.upgrade()
    return SqlRepository(db)


@pytest.fixture
def store(tmp_path: Path) -> VideoStore:
    return VideoStore(tmp_path / "videos")


# ---------------------------------------------------------------------- SQLite


def test_migrations_create_schema_idempotently(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'm.sqlite'}")
    db.upgrade()
    db.upgrade()
    tables = set(inspect(db.engine).get_table_names())
    assert tables == {"channels", "videos", "stage_runs", "alembic_version"}


def test_migration_matches_models(tmp_path: Path) -> None:
    """Fails if someone changes schema.py without generating a migration."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from momenta.storage.schema import Base

    db = Database(f"sqlite:///{tmp_path / 'd.sqlite'}")
    db.upgrade()
    with db.engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == []


def test_channel_and_videos_roundtrip(repo: SqlRepository) -> None:
    ch = Channel(id="UC1", title="Channel", uploads_playlist_id="UU1")
    repo.save_channel(ch)
    assert repo.get_channel("UC1") == ch
    v1, v2 = (
        f.video("a", channel_id="UC1"),
        f.video("b", channel_id="UC1", published_at=datetime(2027, 1, 1, tzinfo=UTC)),
    )
    repo.save_videos([v1, v2])
    repo.save_videos([v1])  # upsert
    assert repo.get_video("a") == v1
    assert repo.get_video("missing") is None
    assert [v.id for v in repo.list_videos("UC1")] == ["b", "a"]
    assert [v.id for v in repo.list_videos("UC1", limit=1)] == ["b"]


def test_stage_runs(repo: SqlRepository) -> None:
    r1 = repo.start_run("vid1", "comments", None)
    repo.finish_run(r1, "failed", error="boom")
    r2 = repo.start_run("vid1", "comments", None)
    repo.finish_run(r2, "done", records=10)
    runs = repo.latest_runs(["vid1"])
    assert len(runs) == 1 and runs[0].status == "done" and runs[0].records == 10
    assert runs[0].duration_s is not None


# ---------------------------------------------------------------------- JSON files


def test_step_files_roundtrip(store: VideoStore) -> None:
    c1 = f.comment("12:00 great", "a", likes=5, replies=[("agreed", "b"), ("yes", "c")])
    coll = f.collection([c1, f.comment("other", "d")], truncated=True, reported_total=99)
    transcript = f.transcript([(0, 5, "hello"), (5, 9.5, "world")])
    result = f.result(Criterion.TIMESTAMPS, [f.candidate(Criterion.TIMESTAMPS, 10, 50)])

    store.write("vid1", "comments", coll, version="api", fingerprint="c1")
    store.write("vid1", "transcript", transcript, version="test", fingerprint="t1")
    store.write("vid1", "timestamps", result, version="timestamps-1.1", fingerprint="fp1")

    assert store.read("vid1", "comments", CommentCollection) == coll
    assert store.read("vid1", "transcript", Transcript) == transcript
    assert store.read("vid1", "timestamps", CriterionResult) == result
    info = store.info("vid1", "timestamps")
    assert info is not None and info.fingerprint == "fp1" and info.version == "timestamps-1.1"
    assert store.video_ids() == ["vid1"]
    files = sorted(p.name for p in store.video_dir("vid1").iterdir())
    assert files == ["comments.json", "timestamps.json", "transcript.json"]  # no temp leftovers


def test_rewrite_replaces_file(store: VideoStore) -> None:
    store.write("vid1", "transcript", f.transcript([(0, 5, "old")]), version="v", fingerprint="a")
    new = f.transcript([(0, 3, "new")])
    store.write("vid1", "transcript", new, version="v", fingerprint="b")
    assert store.read("vid1", "transcript", Transcript) == new


def test_missing_or_corrupt_files_read_as_absent(store: VideoStore) -> None:
    assert store.read("x", "comments", CommentCollection) is None
    assert store.info("x", "comments") is None
    path = store.path("vid1", "comments")
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert store.read("vid1", "comments", CommentCollection) is None
    path.write_text(json.dumps({"step": "comments", "data": {"unexpected": 1}}))
    assert store.read("vid1", "comments", CommentCollection) is None
