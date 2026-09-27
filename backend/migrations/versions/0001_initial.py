"""Phase 1 schema (previously created with metadata.create_all).

Databases created by the Phase 1 app are stamped at this revision automatically
by app/migrate.py, so this migration only runs on empty databases.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "families",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("owner_id", sa.Uuid(), nullable=True),
        sa.Column("pin_hash", sa.String(128), nullable=True),
        sa.Column("pin_updated_at", TZ, nullable=True),
        sa.Column("created_at", TZ, nullable=False),
    )
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("email", sa.String(320), nullable=False),
        sa.Column("display_name", sa.String(80), nullable=False),
        sa.Column("password_hash", sa.String(128), nullable=False),
        sa.Column("family_id", sa.Uuid(), sa.ForeignKey("families.id"), nullable=True),
        sa.Column("created_at", TZ, nullable=False),
        sa.Column("pin_failed_attempts", sa.Integer(), nullable=False),
        sa.Column("pin_locked_until", TZ, nullable=True),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_index("ix_users_family_id", "users", ["family_id"])
    with op.batch_alter_table("families") as b:
        b.create_foreign_key("fk_families_owner_id", "users", ["owner_id"], ["id"])
    op.create_table(
        "voiceprints",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False, unique=True),
        sa.Column("embedding", sa.LargeBinary(), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("speech_seconds", sa.Float(), nullable=False),
        sa.Column("consent_phrase", sa.String(500), nullable=False),
        sa.Column("consented_at", TZ, nullable=False),
        sa.Column("created_at", TZ, nullable=False),
    )
    op.create_table(
        "invites",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("token", sa.String(64), nullable=False),
        sa.Column("family_id", sa.Uuid(), sa.ForeignKey("families.id"), nullable=False),
        sa.Column("created_by_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("expires_at", TZ, nullable=False),
        sa.Column("revoked_at", TZ, nullable=True),
        sa.Column("uses", sa.Integer(), nullable=False),
        sa.Column("created_at", TZ, nullable=False),
    )
    op.create_index("ix_invites_token", "invites", ["token"], unique=True)
    op.create_table(
        "verification_logs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("requested_by_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("claimed_user_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("verdict", sa.String(16), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("speech_seconds", sa.Float(), nullable=False),
        sa.Column("created_at", TZ, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("verification_logs")
    op.drop_index("ix_invites_token", "invites")
    op.drop_table("invites")
    op.drop_table("voiceprints")
    with op.batch_alter_table("families") as b:
        b.drop_constraint("fk_families_owner_id", type_="foreignkey")
    op.drop_index("ix_users_family_id", "users")
    op.drop_index("ix_users_email", "users")
    op.drop_table("users")
    op.drop_table("families")
