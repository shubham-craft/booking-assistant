"""Add rate_limit_counts

One row per caller per time window, for the limits on login, sign-up and
chat messages (app/ratelimit.py). In the database so every server process
shares the same counts.

Revision ID: 259b1e92bac5
Revises: c7862841ef05
Create Date: 2026-12-27 12:52:25.995213

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '259b1e92bac5'
down_revision: Union[str, Sequence[str], None] = 'c7862841ef05'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table('rate_limit_counts',
    sa.Column('bucket', sa.String(length=64), nullable=False),
    sa.Column('window_start', sa.DateTime(timezone=True), nullable=False),
    sa.Column('count', sa.Integer(), nullable=False),
    sa.PrimaryKeyConstraint('bucket', 'window_start', name=op.f('pk_rate_limit_counts'))
    )
    op.create_index(op.f('ix_rate_limit_counts_window_start'), 'rate_limit_counts', ['window_start'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_rate_limit_counts_window_start'), table_name='rate_limit_counts')
    op.drop_table('rate_limit_counts')
