"""Record which key encrypted a voiceprint's embeddings.

Existing rows stay plaintext (key id NULL) until scripts/rotate_embedding_key.py
re-encrypts them with the configured key.

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("voiceprints") as b:
        b.add_column(sa.Column("embedding_key_id", sa.String(32), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("voiceprints") as b:
        b.drop_column("embedding_key_id")
