"""Challenge protocol v2: multi-step sessions (Quick / Strong Check).

Revision ID: 0007
Revises: 0006
"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None
TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "challenge_sessions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("issued_to_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("claimed_user_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("mode", sa.String(16), nullable=False),
        sa.Column("protocol_version", sa.String(8), nullable=False),
        sa.Column("protocol", sa.JSON(), nullable=False),
        sa.Column("observations", sa.JSON(), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("current_step", sa.Integer(), nullable=False),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("expires_at", TZ, nullable=False),
        sa.Column("completed_at", TZ, nullable=True),
    )
    op.create_index("ix_challenge_sessions_issued_to_id", "challenge_sessions", ["issued_to_id"])
    with op.batch_alter_table("challenges") as b:
        b.add_column(sa.Column("session_id", sa.Uuid(), nullable=True))
        b.add_column(sa.Column("step_index", sa.Integer(), nullable=True))
        b.add_column(sa.Column("kind", sa.String(16), nullable=True))
        b.create_foreign_key("fk_challenge_session", "challenge_sessions", ["session_id"], ["id"])
        b.create_index("ix_challenges_session_id", ["session_id"])


def downgrade() -> None:
    with op.batch_alter_table("challenges") as b:
        b.drop_index("ix_challenges_session_id")
        b.drop_constraint("fk_challenge_session", type_="foreignkey")
        b.drop_column("kind")
        b.drop_column("step_index")
        b.drop_column("session_id")
    op.drop_index("ix_challenge_sessions_issued_to_id", "challenge_sessions")
    op.drop_table("challenge_sessions")
