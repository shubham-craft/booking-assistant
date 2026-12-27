"""Add an idempotency key to messages

A retried POST /conversations/{id}/messages finds its first attempt by
(conversation_id, idempotency_key), so a retry never runs the turn twice.

Revision ID: c7862841ef05
Revises: e8b3f6a1c920
Create Date: 2026-12-26 17:21:33.154519

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c7862841ef05'
down_revision: Union[str, Sequence[str], None] = 'e8b3f6a1c920'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Nullable: existing rows, and every model and tool row, have no key.
    op.add_column('messages', sa.Column('idempotency_key', sa.String(length=200), nullable=True))
    op.create_unique_constraint('one_message_per_key', 'messages', ['conversation_id', 'idempotency_key'])


def downgrade() -> None:
    op.drop_constraint('one_message_per_key', 'messages', type_='unique')
    op.drop_column('messages', 'idempotency_key')
