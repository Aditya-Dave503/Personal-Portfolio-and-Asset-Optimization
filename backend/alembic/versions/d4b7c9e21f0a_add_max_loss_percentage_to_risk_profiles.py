"""add max_loss_percentage to risk_profiles

Revision ID: d4b7c9e21f0a
Revises: a68422948337
Create Date: 2026-12-02 01:03:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d4b7c9e21f0a"
down_revision: Union[str, Sequence[str], None] = "a68422948337"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable max_loss_percentage column without altering existing rows."""
    op.add_column(
        "risk_profiles",
        sa.Column("max_loss_percentage", sa.Numeric(precision=6, scale=2), nullable=True),
    )


def downgrade() -> None:
    """Remove max_loss_percentage column."""
    op.drop_column("risk_profiles", "max_loss_percentage")
