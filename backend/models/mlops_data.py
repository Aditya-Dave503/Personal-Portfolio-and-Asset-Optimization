"""SQLAlchemy data models for MLOps auto-update settings, training audit logs, and model artifacts."""

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Optional

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Index,
    Integer,
    LargeBinary,
    Numeric,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from core.database import Base


class ModelTrainingRun(Base):
    """Audit log entry for each asset model training run."""

    __tablename__ = "model_training_runs"

    __table_args__ = (
        Index("ix_mlops_training_asset_date", "asset_code", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_code: Mapped[str] = mapped_column(String(32), nullable=False)
    data_range: Mapped[str] = mapped_column(String(64), nullable=False)
    r2_score: Mapped[Optional[Decimal]] = mapped_column(Numeric(8, 4), nullable=True)
    cv_mae: Mapped[Optional[Decimal]] = mapped_column(Numeric(8, 6), nullable=True)
    cv_rmse: Mapped[Optional[Decimal]] = mapped_column(Numeric(8, 6), nullable=True)
    observations_count: Mapped[int] = mapped_column(Integer, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="SUCCESS")
    trigger_source: Mapped[str] = mapped_column(String(32), nullable=False, default="manual")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class AutomationSettings(Base):
    """Singleton toggle and execution status for scheduled market-data sync and ML retraining."""

    __tablename__ = "mlops_automation_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    auto_update_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    interval_hours: Mapped[int] = mapped_column(Integer, nullable=False, default=24)
    is_running: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    next_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_status: Mapped[str] = mapped_column(String(32), nullable=False, default="IDLE")
    last_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )


class ModelArtifact(Base):
    """Serialized .joblib model bundle persisted in PostgreSQL/SQLite across container restarts."""

    __tablename__ = "mlops_model_artifacts"

    asset_code: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(128), nullable=False)
    payload: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    data_as_of_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )
