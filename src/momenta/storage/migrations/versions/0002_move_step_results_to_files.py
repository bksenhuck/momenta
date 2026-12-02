"""Move step results to JSON files.

Comments, transcripts and analysis artifacts are now stored per video in
``data/videos/<video_id>/<step>.json``. SQLite keeps only the channel/video
index and the run history.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-01 21:45:00
"""

from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("comments", schema=None) as batch_op:
        batch_op.drop_index("ix_comments_video_parent")
    op.drop_table("comments")
    op.drop_table("comment_collections")
    op.drop_table("transcript_segments")
    op.drop_table("transcripts")
    op.drop_table("artifacts")


def downgrade() -> None:
    raise NotImplementedError(
        "irreversible: step results now live in data/videos/; restore a database backup instead"
    )
