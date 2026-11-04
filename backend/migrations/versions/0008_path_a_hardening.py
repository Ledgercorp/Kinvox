"""Phase 7 Stage 2A: immutable verification-request interaction context.

Revision ID: 0008
Revises: 0007
"""
import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("verification_requests", sa.Column(
        "interaction_context", sa.String(length=32), nullable=False,
        server_default="phone_call",
    ))


def downgrade() -> None:
    op.drop_column("verification_requests", "interaction_context")
