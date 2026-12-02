"""Market data ETL service: seeds CSV history and incrementally syncs live daily returns into SQL."""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

import core.database as database
from ml.indian_market_data import (
    load_gsec_bond_returns,
    load_mcx_gold_returns,
    load_mutual_fund_returns,
    load_nifty_equity_returns,
    resolve_data_directory,
)
from models.market_data import DailyAssetPrice

logger = logging.getLogger(__name__)

CORE_ASSETS = ("NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC")


def _upsert_asset_records(
    session: Session,
    asset_code: str,
    records: List[Dict],
) -> int:
    """Idempotently upsert daily return records for a single asset."""
    if not records:
        return 0

    dialect_name = session.bind.dialect.name if session.bind is not None else "postgresql"
    if dialect_name == "postgresql":
        batch_size = 1000
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            stmt = pg_insert(DailyAssetPrice).values(batch)
            upsert_stmt = stmt.on_conflict_do_update(
                constraint="uq_market_asset_date",
                set_={
                    "daily_return": stmt.excluded.daily_return,
                    "close_price": stmt.excluded.close_price,
                    "source": stmt.excluded.source,
                },
            )
            session.execute(upsert_stmt)
    else:
        existing_map = {
            row.trade_date: row
            for row in session.query(DailyAssetPrice)
            .filter(DailyAssetPrice.asset_code == asset_code)
            .all()
        }
        for rec in records:
            existing = existing_map.get(rec["trade_date"])
            if existing is not None:
                existing.daily_return = rec["daily_return"]
                existing.close_price = rec["close_price"]
                existing.source = rec["source"]
            else:
                session.add(DailyAssetPrice(**rec))

    session.commit()
    return len(records)


def _fetch_yfinance_series(ticker: str, start_date: date, end_date: date) -> pd.Series:
    """Download closing price series lazily via yfinance; returns empty Series on failure."""
    try:
        import yfinance as yf
    except ImportError:
        logger.warning("yfinance not installed; skipping live fetch for %s", ticker)
        return pd.Series(dtype=float)

    try:
        df = yf.download(
            ticker,
            start=(start_date - timedelta(days=5)).isoformat(),
            end=(end_date + timedelta(days=1)).isoformat(),
            auto_adjust=True,
            progress=False,
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)
        close = df["Close"] if "Close" in df else df.iloc[:, 0]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = pd.to_numeric(close, errors="coerce").dropna()
        close.index = pd.to_datetime(close.index).tz_localize(None)
        return close.sort_index()
    except Exception as exc:
        logger.warning("Live yfinance fetch failed for %s: %s", ticker, exc)
        return pd.Series(dtype=float)


def fetch_incremental_live_records(
    session: Session,
    today: Optional[date] = None,
) -> Dict[str, List[Dict]]:
    """Fetch incremental post-CSV daily returns per asset using latest stored trade_date."""
    target_end = today or datetime.now(timezone.utc).date()

    latest_dates = dict(
        session.query(DailyAssetPrice.asset_code, func.max(DailyAssetPrice.trade_date))
        .group_by(DailyAssetPrice.asset_code)
        .all()
    )

    live_records: Dict[str, List[Dict]] = {asset: [] for asset in CORE_ASSETS}
    min_start = min((d for d in latest_dates.values() if d is not None), default=target_end - timedelta(days=30))
    if min_start >= target_end:
        return live_records

    nifty_prices = _fetch_yfinance_series("^NSEI", min_start, target_end)
    gold_prices = _fetch_yfinance_series("GOLDBEES.NS", min_start, target_end)
    if gold_prices.empty:
        gold_prices = _fetch_yfinance_series("GC=F", min_start, target_end)

    def _to_records(asset_code: str, prices: pd.Series, source: str) -> List[Dict]:
        if prices.empty or len(prices) < 2:
            return []
        cutoff = latest_dates.get(asset_code)
        rets = prices.pct_change().dropna()
        out = []
        for idx, ret_val in rets.items():
            dt = pd.Timestamp(idx).date()
            if cutoff is not None and dt <= cutoff:
                continue
            if dt > target_end:
                continue
            px = float(prices.loc[idx])
            out.append({
                "asset_code": asset_code,
                "trade_date": dt,
                "close_price": Decimal(str(round(px, 4))),
                "daily_return": Decimal(str(round(float(ret_val), 6))),
                "source": source,
            })
        return out

    nifty_recs = _to_records("NIFTY_EQUITIES", nifty_prices, "yfinance_live")
    live_records["NIFTY_EQUITIES"] = nifty_recs
    # Broad equity-oriented MF benchmark proxy when scheme-level AMFI NAVs are unavailable
    if nifty_recs:
        mf_cutoff = latest_dates.get("MUTUAL_FUNDS")
        live_records["MUTUAL_FUNDS"] = [
            {
                **r,
                "asset_code": "MUTUAL_FUNDS",
                "close_price": None,
                "daily_return": Decimal(str(round(float(r["daily_return"]) * 0.85, 6))),
                "source": "equity_mf_proxy",
            }
            for r in nifty_recs
            if mf_cutoff is None or r["trade_date"] > mf_cutoff
        ]

    live_records["MCX_GOLD"] = _to_records("MCX_GOLD", gold_prices, "yfinance_live")

    # Sovereign 10Y G-Sec daily carry accrual aligned to equity trading calendar
    gsec_cutoff = latest_dates.get("GOVT_10Y_GSEC")
    if nifty_recs:
        daily_carry = Decimal(str(round(0.068 / 252.0, 6)))
        live_records["GOVT_10Y_GSEC"] = [
            {
                "asset_code": "GOVT_10Y_GSEC",
                "trade_date": r["trade_date"],
                "close_price": None,
                "daily_return": daily_carry,
                "source": "rbi_carry_proxy",
            }
            for r in nifty_recs
            if gsec_cutoff is None or r["trade_date"] > gsec_cutoff
        ]

    return live_records


def ingest_market_data(
    data_dir: Optional[Path] = None,
    session: Optional[Session] = None,
    fetch_live: bool = True,
    seed_from_csv: bool = True,
) -> Dict[str, int]:
    """
    Seed historical CSV data (if empty or requested) and incrementally sync live market data.
    Returns count of records upserted per asset_code.
    """
    should_close_session = False
    if session is None:
        session = database.SessionLocal()
        should_close_session = True

    results: Dict[str, int] = {asset: 0 for asset in CORE_ASSETS}

    try:
        existing_counts = dict(
            session.query(DailyAssetPrice.asset_code, func.count(DailyAssetPrice.id))
            .group_by(DailyAssetPrice.asset_code)
            .all()
        )

        # 1. Seed CSV baseline if missing or explicitly requested and DB is unpopulated
        if seed_from_csv and any(existing_counts.get(a, 0) == 0 for a in CORE_ASSETS):
            resolved_dir = data_dir or resolve_data_directory()
            loaders = {
                "NIFTY_EQUITIES": load_nifty_equity_returns,
                "MUTUAL_FUNDS": load_mutual_fund_returns,
                "MCX_GOLD": load_mcx_gold_returns,
                "GOVT_10Y_GSEC": load_gsec_bond_returns,
            }
            for asset_code, loader_fn in loaders.items():
                if existing_counts.get(asset_code, 0) > 0:
                    continue
                series = loader_fn(resolved_dir)
                csv_records = [
                    {
                        "asset_code": asset_code,
                        "trade_date": pd.to_datetime(dt).date(),
                        "close_price": None,
                        "daily_return": Decimal(str(round(float(ret), 6))),
                        "source": "csv_seed",
                    }
                    for dt, ret in series.items()
                ]
                results[asset_code] += _upsert_asset_records(session, asset_code, csv_records)

        # 2. Fetch incremental live updates post latest stored date
        if fetch_live:
            live_by_asset = fetch_incremental_live_records(session)
            for asset_code, live_recs in live_by_asset.items():
                results[asset_code] += _upsert_asset_records(session, asset_code, live_recs)

        return results

    except Exception as exc:
        session.rollback()
        logger.error("Market data ingestion failed: %s", exc)
        raise
    finally:
        if should_close_session:
            session.close()


def load_synchronized_market_data_from_db(session: Session) -> pd.DataFrame:
    """Load and inner-join daily returns across the 4 core assets directly from SQL."""
    rows = (
        session.query(
            DailyAssetPrice.asset_code,
            DailyAssetPrice.trade_date,
            DailyAssetPrice.daily_return,
        )
        .filter(DailyAssetPrice.asset_code.in_(CORE_ASSETS))
        .order_by(DailyAssetPrice.trade_date)
        .all()
    )
    if not rows:
        return pd.DataFrame(columns=list(CORE_ASSETS))

    df = pd.DataFrame(
        [
            {
                "asset_code": r.asset_code,
                "trade_date": pd.Timestamp(r.trade_date),
                "daily_return": float(r.daily_return),
            }
            for r in rows
        ]
    )
    pivoted = df.pivot_table(
        index="trade_date",
        columns="asset_code",
        values="daily_return",
        aggfunc="last",
    )
    missing_cols = [c for c in CORE_ASSETS if c not in pivoted.columns]
    if missing_cols:
        return pd.DataFrame(columns=list(CORE_ASSETS))

    return pivoted[list(CORE_ASSETS)].dropna().sort_index()
