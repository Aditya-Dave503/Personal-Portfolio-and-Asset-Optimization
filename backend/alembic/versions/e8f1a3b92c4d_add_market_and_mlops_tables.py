"""add market data and mlops automation tables

Revision ID: e8f1a3b92c4d
Revises: d4b7c9e21f0a
Create Date: 2026-12-02 18:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e8f1a3b92c4d"
down_revision: Union[str, Sequence[str], None] = "d4b7c9e21f0a"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create daily_asset_prices, model_training_runs, mlops_automation_settings, and mlops_model_artifacts."""
    op.create_table(
        "daily_asset_prices",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("asset_code", sa.String(length=32), nullable=False),
        sa.Column("trade_date", sa.Date(), nullable=False),
        sa.Column("close_price", sa.Numeric(precision=14, scale=4), nullable=True),
        sa.Column("daily_return", sa.Numeric(precision=12, scale=6), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False, server_default="csv_seed"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("asset_code", "trade_date", name="uq_market_asset_date"),
    )
    op.create_index("ix_market_asset_date", "daily_asset_prices", ["asset_code", "trade_date"])

    op.create_table(
        "model_training_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("asset_code", sa.String(length=32), nullable=False),
        sa.Column("data_range", sa.String(length=64), nullable=False),
        sa.Column("r2_score", sa.Numeric(precision=8, scale=4), nullable=True),
        sa.Column("cv_mae", sa.Numeric(precision=8, scale=6), nullable=True),
        sa.Column("cv_rmse", sa.Numeric(precision=8, scale=6), nullable=True),
        sa.Column("observations_count", sa.Integer(), nullable=False),
        sa.Column("artifact_path", sa.String(length=255), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("trigger_source", sa.String(length=32), nullable=False, server_default="manual"),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_mlops_training_asset_date", "model_training_runs", ["asset_code", "created_at"])

    op.create_table(
        "mlops_automation_settings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("auto_update_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("interval_hours", sa.Integer(), nullable=False),
        sa.Column("is_running", sa.Boolean(), nullable=False),
        sa.Column("last_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_status", sa.String(length=32), nullable=False),
        sa.Column("last_message", sa.Text(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "mlops_model_artifacts",
        sa.Column("asset_code", sa.String(length=64), nullable=False),
        sa.Column("filename", sa.String(length=128), nullable=False),
        sa.Column("payload", sa.LargeBinary(), nullable=False),
        sa.Column("data_as_of_date", sa.Date(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("asset_code"),
    )


def downgrade() -> None:
    """Drop MLOps and market data tables."""
    op.drop_table("mlops_model_artifacts")
    op.drop_table("mlops_automation_settings")
    op.drop_index("ix_mlops_training_asset_date", table_name="model_training_runs")
    op.drop_table("model_training_runs")
    op.drop_index("ix_market_asset_date", table_name="daily_asset_prices")
    op.drop_table("daily_asset_prices")
