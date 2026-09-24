"""Identity binding: pending members, approvals, per-person invites, voiceprint
ownership, family-level PIN lockout, audit trail.

Existing members are grandfathered as "active": they were in the family before
approval existed. Owners should review the member list.

Revision ID: 0004
Revises: 0003
"""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None
TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    with op.batch_alter_table("users") as b:
        b.add_column(sa.Column("member_status", sa.String(16), nullable=False, server_default="active"))
        b.add_column(sa.Column("approved_by_id", sa.Uuid(), nullable=True))
        b.add_column(sa.Column("approved_at", TZ, nullable=True))
        b.add_column(sa.Column("joined_via_invite_id", sa.Uuid(), nullable=True))
    with op.batch_alter_table("users") as b:
        b.create_foreign_key("fk_users_joined_via_invite", "invites", ["joined_via_invite_id"], ["id"])
        b.create_foreign_key("fk_users_approved_by", "users", ["approved_by_id"], ["id"])
    with op.batch_alter_table("invites") as b:
        b.add_column(sa.Column("intended_name", sa.String(80), nullable=True))
        b.add_column(sa.Column("max_uses", sa.Integer(), nullable=True))
    with op.batch_alter_table("voiceprints") as b:
        b.add_column(sa.Column("enrolled_by_id", sa.Uuid(), nullable=True))
        b.add_column(sa.Column("version", sa.Integer(), nullable=False, server_default="1"))
    with op.batch_alter_table("voiceprints") as b:
        b.create_foreign_key("fk_voiceprints_enrolled_by", "users", ["enrolled_by_id"], ["id"])
    with op.batch_alter_table("families") as b:
        b.add_column(sa.Column("pin_version", sa.Integer(), nullable=False, server_default="0"))
        b.add_column(sa.Column("pin_failed_attempts", sa.Integer(), nullable=False, server_default="0"))
        b.add_column(sa.Column("pin_locked_until", TZ, nullable=True))
    op.create_table(
        "audit_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("family_id", sa.Uuid(), sa.ForeignKey("families.id"), nullable=True),
        sa.Column("actor_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("subject_id", sa.Uuid(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("event", sa.String(48), nullable=False),
        sa.Column("detail", sa.JSON(), nullable=True),
        sa.Column("ip", sa.String(64), nullable=True),
        sa.Column("created_at", TZ, nullable=False),
    )
    op.create_index("ix_audit_events_family_id", "audit_events", ["family_id"])
    op.create_index("ix_audit_events_event", "audit_events", ["event"])
    op.create_index("ix_audit_events_created_at", "audit_events", ["created_at"])
    # Existing voiceprints were created by their owners.
    op.execute("UPDATE voiceprints SET enrolled_by_id = user_id WHERE enrolled_by_id IS NULL")


def downgrade() -> None:
    op.drop_index("ix_audit_events_created_at", "audit_events")
    op.drop_index("ix_audit_events_event", "audit_events")
    op.drop_index("ix_audit_events_family_id", "audit_events")
    op.drop_table("audit_events")
    with op.batch_alter_table("families") as b:
        b.drop_column("pin_locked_until")
        b.drop_column("pin_failed_attempts")
        b.drop_column("pin_version")
    with op.batch_alter_table("voiceprints") as b:
        b.drop_constraint("fk_voiceprints_enrolled_by", type_="foreignkey")
        b.drop_column("version")
        b.drop_column("enrolled_by_id")
    with op.batch_alter_table("invites") as b:
        b.drop_column("max_uses")
        b.drop_column("intended_name")
    with op.batch_alter_table("users") as b:
        b.drop_constraint("fk_users_joined_via_invite", type_="foreignkey")
        b.drop_constraint("fk_users_approved_by", type_="foreignkey")
        b.drop_column("joined_via_invite_id")
        b.drop_column("approved_at")
        b.drop_column("approved_by_id")
        b.drop_column("member_status")
