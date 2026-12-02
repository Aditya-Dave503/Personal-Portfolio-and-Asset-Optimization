"""MLOps automation service: toggle configuration, DB-backed retraining, artifact sync, and holding refresh."""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import func
from sqlalchemy.orm import Session

import core.database as database
from ml.indian_market_data import get_synchronized_market_data, resolve_data_directory
from ml.ml_engine import MODEL_DIR, train_and_forecast_from_dataframe
from ml.risk_profiler import MODEL_PATH as RISK_MODEL_PATH, train_risk_profiling_model
from models.holding import Holding
from models.market_data import DailyAssetPrice
from models.mlops_data import AutomationSettings, ModelArtifact, ModelTrainingRun
from services.market_data_ingestion import (
    CORE_ASSETS,
    ingest_market_data,
    load_synchronized_market_data_from_db,
)

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def get_or_create_settings(db: Session) -> AutomationSettings:
    """Return the singleton automation configuration row, creating defaults if absent."""
    settings_row = db.query(AutomationSettings).filter(AutomationSettings.id == 1).first()
    if settings_row is None:
        settings_row = AutomationSettings(
            id=1,
            auto_update_enabled=False,
            interval_hours=24,
            is_running=False,
            last_status="IDLE",
            last_message="Automation initialized (auto-update OFF by default).",
        )
        db.add(settings_row)
        db.commit()
        db.refresh(settings_row)
    return settings_row


def update_automation_settings(
    db: Session,
    *,
    auto_update_enabled: Optional[bool] = None,
    interval_hours: Optional[int] = None,
) -> AutomationSettings:
    """Update auto-update toggle state and schedule interval."""
    settings_row = get_or_create_settings(db)
    if auto_update_enabled is not None:
        settings_row.auto_update_enabled = bool(auto_update_enabled)
    if interval_hours is not None:
        if not 1 <= interval_hours <= 168:
            raise ValueError("interval_hours must be between 1 and 168.")
        settings_row.interval_hours = int(interval_hours)

    if settings_row.auto_update_enabled:
        base_time = settings_row.last_run_at or _utcnow()
        settings_row.next_run_at = base_time + timedelta(hours=settings_row.interval_hours)
    else:
        settings_row.next_run_at = None

    settings_row.updated_at = _utcnow()
    db.commit()
    db.refresh(settings_row)
    return settings_row


def get_latest_market_date(db: Session) -> Optional[date]:
    """Return most recent trade_date stored in daily_asset_prices."""
    return db.query(func.max(DailyAssetPrice.trade_date)).scalar()


def log_training_run_to_db(
    db: Session,
    *,
    asset_code: str,
    data_range: str,
    observations_count: int,
    artifact_path: str,
    cv_rmse: Optional[float] = None,
    cv_mae: Optional[float] = None,
    r2_score: Optional[float] = None,
    status_label: str = "SUCCESS",
    trigger_source: str = "manual",
    error_message: Optional[str] = None,
) -> ModelTrainingRun:
    """Persist an MLOps training audit entry."""
    entry = ModelTrainingRun(
        asset_code=asset_code,
        data_range=data_range,
        observations_count=observations_count,
        artifact_path=artifact_path,
        cv_rmse=Decimal(str(round(cv_rmse, 6))) if cv_rmse is not None else None,
        cv_mae=Decimal(str(round(cv_mae, 6))) if cv_mae is not None else None,
        r2_score=Decimal(str(round(max(min(r2_score, 9.9999), -9.9999), 4))) if r2_score is not None else None,
        status=status_label,
        trigger_source=trigger_source,
        error_message=error_message,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def save_artifacts_to_db(db: Session, as_of_date: Optional[date] = None) -> int:
    """Serialize .joblib bundles from MODEL_DIR into mlops_model_artifacts for container durability."""
    saved_count = 0
    artifact_files: List[tuple[str, Path]] = [
        (asset, MODEL_DIR / f"{asset}_model.joblib") for asset in CORE_ASSETS
    ]
    if RISK_MODEL_PATH.exists():
        artifact_files.append(("RISK_PROFILER", RISK_MODEL_PATH))

    for asset_code, file_path in artifact_files:
        if not file_path.exists():
            continue
        blob = file_path.read_bytes()
        existing = (
            db.query(ModelArtifact)
            .filter(ModelArtifact.asset_code == asset_code)
            .first()
        )
        if existing is not None:
            existing.filename = file_path.name
            existing.payload = blob
            existing.data_as_of_date = as_of_date
            existing.updated_at = _utcnow()
        else:
            db.add(
                ModelArtifact(
                    asset_code=asset_code,
                    filename=file_path.name,
                    payload=blob,
                    data_as_of_date=as_of_date,
                )
            )
        saved_count += 1

    db.commit()
    return saved_count


def restore_artifacts_from_db(db: Session) -> int:
    """Restore .joblib artifacts from DB to local disk if present (prevents Render ephemeral resets)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    rows = db.query(ModelArtifact).all()
    restored = 0
    for row in rows:
        target_path = RISK_MODEL_PATH if row.asset_code == "RISK_PROFILER" else MODEL_DIR / row.filename
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(row.payload)
        restored += 1
    return restored


def refresh_holdings_valuations(db: Session) -> int:
    """Compound Holding.current_value for core asset codes using new daily returns after updated_at."""
    holdings = (
        db.query(Holding)
        .filter(Holding.asset_code.in_(CORE_ASSETS))
        .all()
    )
    if not holdings:
        return 0

    min_updated_date = min(
        (h.updated_at.date() if h.updated_at else date.today()) for h in holdings
    )
    price_rows = (
        db.query(
            DailyAssetPrice.asset_code,
            DailyAssetPrice.trade_date,
            DailyAssetPrice.daily_return,
        )
        .filter(
            DailyAssetPrice.asset_code.in_(CORE_ASSETS),
            DailyAssetPrice.trade_date > min_updated_date,
        )
        .order_by(DailyAssetPrice.trade_date)
        .all()
    )
    if not price_rows:
        return 0

    returns_by_asset: Dict[str, List[tuple[date, float]]] = {}
    for r in price_rows:
        returns_by_asset.setdefault(r.asset_code, []).append((r.trade_date, float(r.daily_return)))

    updated_count = 0
    now_utc = _utcnow()
    for holding in holdings:
        last_dt = holding.updated_at.date() if holding.updated_at else now_utc.date()
        applicable = [
            ret for dt, ret in returns_by_asset.get(holding.asset_code, []) if dt > last_dt
        ]
        if not applicable:
            continue
        factor = 1.0
        for ret in applicable:
            factor *= (1.0 + ret)
        new_val = (Decimal(str(holding.current_value)) * Decimal(str(factor))).quantize(Decimal("0.01"))
        if new_val >= Decimal("0"):
            holding.current_value = new_val
            holding.updated_at = now_utc
            updated_count += 1

    if updated_count > 0:
        db.commit()
    return updated_count


def execute_retraining_pipeline(
    db: Session,
    *,
    data_dir_path: Optional[str] = None,
    force_retrain: bool = True,
    trigger_source: str = "manual",
) -> Dict[str, Any]:
    """Train asset models from DB (falling back to CSVs if DB has <300 rows) and persist audit runs."""
    market_df = load_synchronized_market_data_from_db(db)
    if len(market_df) < 300:
        resolved_dir = resolve_data_directory(data_dir_path) if data_dir_path else resolve_data_directory()
        market_df = get_synchronized_market_data(resolved_dir)

    if market_df.empty:
        raise RuntimeError("No synchronized market return series available for model training.")

    as_of = pd.Timestamp(market_df.index.max()).date()
    data_range_str = f"{market_df.index.min().date()} to {as_of}"

    # Force direct HistGradientBoosting training so .joblib artifacts & real CV metrics refresh
    predictions, _ = train_and_forecast_from_dataframe(
        market_df=market_df,
        macro_df=None,
        retrain=force_retrain,
        use_var_model=False,
    )
    train_risk_profiling_model(retrain=force_retrain)

    runs_logged: List[Dict[str, Any]] = []
    for asset_code, pred_dict in predictions.items():
        artifact_name = f"{asset_code}_model.joblib"
        cv_rmse = float(pred_dict.get("cv_rmse", (pred_dict.get("residual_variance_21d", 0.001) ** 0.5)))
        cv_mae = float(pred_dict.get("cv_mae", cv_rmse * 0.8))
        cv_r2 = float(pred_dict.get("cv_r2", 0.0))
        obs_count = int(pred_dict.get("observations", len(market_df)))

        log_training_run_to_db(
            db=db,
            asset_code=asset_code,
            data_range=data_range_str,
            observations_count=obs_count,
            artifact_path=artifact_name,
            cv_rmse=cv_rmse,
            cv_mae=cv_mae,
            r2_score=cv_r2,
            status_label="SUCCESS",
            trigger_source=trigger_source,
        )
        runs_logged.append({
            "asset_code": asset_code,
            "data_range": data_range_str,
            "cv_rmse": round(cv_rmse, 6),
            "cv_mae": round(cv_mae, 6),
            "r2_score": round(cv_r2, 4),
            "observations": obs_count,
            "artifact_path": artifact_name,
        })

    save_artifacts_to_db(db, as_of_date=as_of)

    return {
        "status": "COMPLETED",
        "message": f"Successfully retrained and audited {len(runs_logged)} asset models.",
        "total_models_trained": len(runs_logged),
        "runs": runs_logged,
    }


def run_full_sync_and_train(
    db: Session,
    *,
    trigger_source: str = "manual",
    force_retrain: bool = True,
    fetch_live: bool = True,
    respect_toggle: bool = False,
    update_holdings: bool = False,
) -> Dict[str, Any]:
    """Orchestrate market ingestion, optional holding refresh, and ML retraining under DB lock."""
    settings_row = get_or_create_settings(db)

    if respect_toggle and not settings_row.auto_update_enabled:
        settings_row.last_status = "SKIPPED"
        settings_row.last_message = "Scheduled sync skipped because auto-update toggle is OFF."
        db.commit()
        return {
            "status": "SKIPPED",
            "message": settings_row.last_message,
            "ingested": {},
            "holdings_updated": 0,
            "total_models_trained": 0,
            "runs": [],
        }

    if settings_row.is_running:
        return {
            "status": "ALREADY_RUNNING",
            "message": "An auto-update job is already in progress.",
            "ingested": {},
            "holdings_updated": 0,
            "total_models_trained": 0,
            "runs": [],
        }

    settings_row.is_running = True
    settings_row.last_status = "RUNNING"
    settings_row.last_message = f"Started {trigger_source} market sync and retraining."
    db.commit()

    try:
        ingested = ingest_market_data(session=db, fetch_live=fetch_live, seed_from_csv=True)
        holdings_updated = refresh_holdings_valuations(db) if update_holdings else 0
        train_result = execute_retraining_pipeline(
            db=db,
            force_retrain=force_retrain,
            trigger_source=trigger_source,
        )

        now_utc = _utcnow()
        settings_row.is_running = False
        settings_row.last_run_at = now_utc
        settings_row.next_run_at = (
            now_utc + timedelta(hours=settings_row.interval_hours)
            if settings_row.auto_update_enabled
            else None
        )
        settings_row.last_status = "SUCCESS"
        settings_row.last_message = (
            f"Synced {sum(ingested.values())} records, refreshed {holdings_updated} holding(s), "
            f"retrained {train_result['total_models_trained']} models."
        )
        db.commit()

        return {
            "status": "COMPLETED",
            "message": settings_row.last_message,
            "ingested": ingested,
            "holdings_updated": holdings_updated,
            "total_models_trained": train_result["total_models_trained"],
            "runs": train_result["runs"],
        }
    except Exception as exc:
        db.rollback()
        settings_row = get_or_create_settings(db)
        settings_row.is_running = False
        settings_row.last_run_at = _utcnow()
        settings_row.last_status = "FAILED"
        settings_row.last_message = f"Auto-update failed: {exc}"
        db.commit()

        log_training_run_to_db(
            db=db,
            asset_code="PIPELINE",
            data_range="N/A",
            observations_count=0,
            artifact_path="N/A",
            status_label="FAILED",
            trigger_source=trigger_source,
            error_message=str(exc),
        )
        raise


def run_sync_and_train_background(
    trigger_source: str = "cron",
    force_retrain: bool = True,
    fetch_live: bool = True,
    update_holdings: bool = False,
) -> None:
    """Background-task entrypoint opening its own SQLAlchemy session."""
    session = database.SessionLocal()
    try:
        run_full_sync_and_train(
            session,
            trigger_source=trigger_source,
            force_retrain=force_retrain,
            fetch_live=fetch_live,
            respect_toggle=(trigger_source == "cron"),
            update_holdings=update_holdings,
        )
    except Exception as exc:
        logger.error("Background MLOps sync failed: %s", exc)
    finally:
        session.close()
