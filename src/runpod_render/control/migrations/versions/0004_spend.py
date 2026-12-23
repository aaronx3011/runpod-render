"""spend_hourly and spend_sync: what the providers charged, by hour (docs/spending.md)

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-23 03:30:00
"""

import sqlalchemy as sa
from alembic import op

revision = '0004'
down_revision = '0003'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'spend_hourly',
        sa.Column('provider', sa.String(length=20), nullable=False),
        sa.Column('hour', sa.DateTime(timezone=True), nullable=False),
        sa.Column('item', sa.String(length=200), nullable=False),
        sa.Column('amount_usd', sa.Numeric(precision=16, scale=9), nullable=False),
        sa.PrimaryKeyConstraint('provider', 'hour', 'item'),
    )
    op.create_index('ix_spend_hourly_hour', 'spend_hourly', ['hour'])
    op.create_table(
        'spend_sync',
        sa.Column('provider', sa.String(length=20), nullable=False),
        sa.Column('covered_from', sa.DateTime(timezone=True), nullable=True),
        sa.Column('last_ok_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('last_error', sa.Text(), nullable=True),
        sa.Column('balance_usd', sa.Numeric(precision=16, scale=9), nullable=True),
        sa.PrimaryKeyConstraint('provider'),
    )


def downgrade() -> None:
    op.drop_table('spend_sync')
    op.drop_index('ix_spend_hourly_hour', table_name='spend_hourly')
    op.drop_table('spend_hourly')
