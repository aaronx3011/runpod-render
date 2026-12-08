"""source_job_id: a 2K job (real2k, fast2k) records the draft job it upscales

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-08 18:00:00
"""

import sqlalchemy as sa
from alembic import op

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('jobs', sa.Column('source_job_id', sa.String(length=40), nullable=True))


def downgrade() -> None:
    op.drop_column('jobs', 'source_job_id')
