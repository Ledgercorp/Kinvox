"""Record which key encrypted a voiceprint's embeddings.

Existing rows stay plaintext (key id NULL) after this schema change; the app encrypts them at
startup when a key is configured (app.voiceprints.encrypt_legacy_voiceprints), since migrations
must run without access to the key.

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
