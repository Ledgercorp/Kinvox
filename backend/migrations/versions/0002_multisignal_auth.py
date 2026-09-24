"""Multi-signal authentication: narrowband voiceprints and evidence logging.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("voiceprints") as b:
        b.alter_column("embedding", existing_type=sa.LargeBinary(), nullable=True)
        b.add_column(sa.Column("embedding_narrowband", sa.LargeBinary(), nullable=True))
        b.add_column(sa.Column("enroll_channel", sa.String(16), nullable=True))
        b.add_column(sa.Column("enroll_evidence", sa.JSON(), nullable=True))
    with op.batch_alter_table("verification_logs") as b:
        b.alter_column("score", existing_type=sa.Float(), nullable=True)
        b.alter_column("threshold", existing_type=sa.Float(), nullable=True)
        b.alter_column("verdict", existing_type=sa.String(16), type_=sa.String(32))
        b.add_column(sa.Column("spoof_score", sa.Float(), nullable=True))
        b.add_column(sa.Column("channel", sa.String(16), nullable=True))
        b.add_column(sa.Column("evidence", sa.JSON(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("verification_logs") as b:
        b.drop_column("evidence")
        b.drop_column("channel")
        b.drop_column("spoof_score")
        b.alter_column("verdict", existing_type=sa.String(32), type_=sa.String(16))
        b.alter_column("threshold", existing_type=sa.Float(), nullable=False)
        b.alter_column("score", existing_type=sa.Float(), nullable=False)
    with op.batch_alter_table("voiceprints") as b:
        b.drop_column("enroll_evidence")
        b.drop_column("enroll_channel")
        b.drop_column("embedding_narrowband")
        b.alter_column("embedding", existing_type=sa.LargeBinary(), nullable=False)
