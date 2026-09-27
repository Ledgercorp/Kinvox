"""Challenge-response liveness: one-time phrases.

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None
TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "challenges",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("issued_to_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("claimed_user_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("phrase", sa.String(80), nullable=False),
        sa.Column("issued_at", TZ, nullable=False),
        sa.Column("expires_at", TZ, nullable=False),
        sa.Column("used_at", TZ, nullable=True),
        sa.Column("recognized_text", sa.String(500), nullable=True),
        sa.Column("match_score", sa.Float(), nullable=True),
        sa.Column("passed", sa.Boolean(), nullable=True),
        sa.Column("status", sa.String(32), nullable=True),
        sa.Column("asr_model", sa.String(64), nullable=True),
        sa.Column("asr_hash", sa.String(64), nullable=True),
        sa.Column("verification_log_id", sa.Uuid(), sa.ForeignKey("verification_logs.id"), nullable=True),
    )
    op.create_index("ix_challenges_issued_to_id", "challenges", ["issued_to_id"])


def downgrade() -> None:
    op.drop_index("ix_challenges_issued_to_id", "challenges")
    op.drop_table("challenges")
