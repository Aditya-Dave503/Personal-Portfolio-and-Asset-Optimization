"""SQLAlchemy data model for historical and live daily market asset returns."""

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Optional

from sqlalchemy import (
    Date,
    DateTime,
    Index,
    Integer,
    Numeric,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from core.database import Base


class DailyAssetPrice(Base):
    """Daily market price/return observations seeded from CSVs and updated incrementally."""

    __tablename__ = "daily_asset_prices"

    __table_args__ = (
        UniqueConstraint("asset_code", "trade_date", name="uq_market_asset_date"),
        Index("ix_market_asset_date", "asset_code", "trade_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    asset_code: Mapped[str] = mapped_column(String(32), nullable=False)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    close_price: Mapped[Optional[Decimal]] = mapped_column(Numeric(14, 4), nullable=True)
    daily_return: Mapped[Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="csv_seed")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
