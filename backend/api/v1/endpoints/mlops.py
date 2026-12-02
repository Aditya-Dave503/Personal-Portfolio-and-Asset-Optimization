"""FastAPI endpoints for MLOps market-data auto-update settings, sync triggers, and training logs."""

import hmac
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from core.config import settings
from core.database import get_db
from core.security import get_current_user_id, verify_access_token
from models.mlops_data import ModelTrainingRun
from models.user import User
from schemas.mlops import (
    AutomationSettingsRead,
    AutomationSettingsUpdate,
    ModelTrainingRunRead,
    SyncTrainRequest,
    SyncTrainResponse,
)
from services.mlops_automation import (
    get_latest_market_date,
    get_or_create_settings,
    run_full_sync_and_train,
    run_sync_and_train_background,
    update_automation_settings,
)

router = APIRouter(prefix="/mlops", tags=["MLOps"])
_optional_bearer = HTTPBearer(auto_error=False)


def _is_mlops_admin(user_id: int, db: Session) -> bool:
    """Return True only when the authenticated user's email is in MLOPS_ADMIN_EMAILS."""
    admin_emails = settings.mlops_admin_emails_set
    if not admin_emails:
        return False
    user = db.query(User).filter(User.id == user_id).first()
    return bool(user and user.email and user.email.strip().lower() in admin_emails)


def _authorize_sync_caller(
    x_cron_secret: Optional[str] = Header(default=None, alias="X-Cron-Secret"),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_optional_bearer),
    db: Session = Depends(get_db),
) -> str:
    """Allow either a valid CRON_SECRET header or an explicitly allowlisted admin JWT user."""
    if x_cron_secret is not None:
        if settings.CRON_SECRET and hmac.compare_digest(x_cron_secret, settings.CRON_SECRET):
            return "cron"
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid cron secret",
        )

    if credentials is not None:
        user_id = verify_access_token(credentials.credentials)
        if not _is_mlops_admin(user_id, db):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin privileges required to modify MLOps settings or trigger retraining.",
            )
        return "manual"

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required",
    )


@router.get("/settings", response_model=AutomationSettingsRead, summary="Get auto-update settings")
def get_mlops_settings(
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    row = get_or_create_settings(db)
    latest_dt = get_latest_market_date(db)
    return AutomationSettingsRead(
        auto_update_enabled=row.auto_update_enabled,
        interval_hours=row.interval_hours,
        is_running=row.is_running,
        last_run_at=row.last_run_at,
        next_run_at=row.next_run_at,
        last_status=row.last_status,
        last_message=row.last_message,
        latest_market_date=latest_dt,
        can_manage=_is_mlops_admin(user_id, db),
    )


@router.patch("/settings", response_model=AutomationSettingsRead, summary="Toggle auto-update settings")
def patch_mlops_settings(
    payload: AutomationSettingsUpdate,
    _caller_source: str = Depends(_authorize_sync_caller),
    db: Session = Depends(get_db),
):
    try:
        row = update_automation_settings(
            db,
            auto_update_enabled=payload.auto_update_enabled,
            interval_hours=payload.interval_hours,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    latest_dt = get_latest_market_date(db)
    return AutomationSettingsRead(
        auto_update_enabled=row.auto_update_enabled,
        interval_hours=row.interval_hours,
        is_running=row.is_running,
        last_run_at=row.last_run_at,
        next_run_at=row.next_run_at,
        last_status=row.last_status,
        last_message=row.last_message,
        latest_market_date=latest_dt,
        can_manage=True,
    )


@router.get("/runs", response_model=List[ModelTrainingRunRead], summary="List recent model training audit runs")
def list_training_runs(
    limit: int = 20,
    _user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    safe_limit = max(1, min(limit, 100))
    return (
        db.query(ModelTrainingRun)
        .order_by(ModelTrainingRun.created_at.desc(), ModelTrainingRun.id.desc())
        .limit(safe_limit)
        .all()
    )


@router.post("/sync-and-train", response_model=SyncTrainResponse, summary="Sync market data and retrain ML models")
def sync_and_train(
    background_tasks: BackgroundTasks,
    payload: SyncTrainRequest = SyncTrainRequest(),
    caller_source: str = Depends(_authorize_sync_caller),
    db: Session = Depends(get_db),
):
    settings_row = get_or_create_settings(db)

    if caller_source == "cron" and not settings_row.auto_update_enabled:
        return SyncTrainResponse(
            status="SKIPPED",
            message="Scheduled sync skipped because auto-update toggle is OFF.",
        )

    if settings_row.is_running:
        return SyncTrainResponse(
            status="ALREADY_RUNNING",
            message="An auto-update job is already in progress.",
        )

    if payload.run_sync:
        try:
            result = run_full_sync_and_train(
                db,
                trigger_source=caller_source,
                force_retrain=payload.force_retrain,
                fetch_live=payload.fetch_live,
                respect_toggle=(caller_source == "cron"),
                update_holdings=payload.update_holdings,
            )
            return SyncTrainResponse(**result)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Sync and retrain pipeline failure: {exc}",
            ) from exc

    background_tasks.add_task(
        run_sync_and_train_background,
        trigger_source=caller_source,
        force_retrain=payload.force_retrain,
        fetch_live=payload.fetch_live,
        update_holdings=payload.update_holdings,
    )
    return SyncTrainResponse(
        status="QUEUED",
        message=f"Market sync and model retraining queued ({caller_source}).",
    )
