"""provider columns: jobs and attempts run on RunPod or Modal

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-08 12:00:00
"""

import sqlalchemy as sa
from alembic import op

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('jobs', sa.Column('provider', sa.String(length=20), server_default='runpod', nullable=False))
    op.add_column('attempts', sa.Column('provider', sa.String(length=20), server_default='runpod', nullable=False))


def downgrade() -> None:
    op.drop_column('attempts', 'provider')
    op.drop_column('jobs', 'provider')
