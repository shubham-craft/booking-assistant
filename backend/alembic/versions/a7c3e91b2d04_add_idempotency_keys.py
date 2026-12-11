"""Add idempotency_keys

Revision ID: a7c3e91b2d04
Revises: 1232edf61ca5
Create Date: 2026-12-11 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'a7c3e91b2d04'
down_revision: Union[str, Sequence[str], None] = '1232edf61ca5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # One row per keyed hold request. The primary key is (customer_id, key), so
    # one customer's key can never match another customer's stored answer, and a
    # second copy of a request waits on the first copy's uncommitted row.
    # created_at is indexed for the 24-hour cleanup, which deletes by age.
    op.create_table('idempotency_keys',
    sa.Column('customer_id', sa.Integer(), nullable=False),
    sa.Column('key', sa.String(length=200), nullable=False),
    sa.Column('request_hash', sa.String(length=64), nullable=False),
    sa.Column('response', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['customer_id'], ['customers.id'], name=op.f('fk_idempotency_keys_customer_id_customers')),
    sa.PrimaryKeyConstraint('customer_id', 'key', name=op.f('pk_idempotency_keys'))
    )
    op.create_index(op.f('ix_idempotency_keys_created_at'), 'idempotency_keys', ['created_at'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_idempotency_keys_created_at'), table_name='idempotency_keys')
    op.drop_table('idempotency_keys')
