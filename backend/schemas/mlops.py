"""Pydantic schemas for MLOps auto-update settings, sync triggers, and training audit logs."""

from datetime import date, datetime
from decimal import Decimal
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class AutomationSettingsRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    auto_update_enabled: bool
    interval_hours: int
    is_running: bool
    last_run_at: Optional[datetime] = None
    next_run_at: Optional[datetime] = None
    last_status: str
    last_message: Optional[str] = None
    latest_market_date: Optional[date] = None
    can_manage: bool = False


class AutomationSettingsUpdate(BaseModel):
    auto_update_enabled: Optional[bool] = None
    interval_hours: Optional[int] = Field(None, ge=1, le=168)


class SyncTrainRequest(BaseModel):
    force_retrain: bool = True
    fetch_live: bool = True
    run_sync: bool = False
    update_holdings: bool = False


class ModelRunSummary(BaseModel):
    asset_code: str
    data_range: str
    cv_rmse: float
    cv_mae: float
    r2_score: float = 0.0
    observations: int
    artifact_path: str


class SyncTrainResponse(BaseModel):
    status: str
    message: str
    ingested: Dict[str, int] = Field(default_factory=dict)
    holdings_updated: int = 0
    total_models_trained: int = 0
    runs: List[ModelRunSummary] = Field(default_factory=list)


class ModelTrainingRunRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    asset_code: str
    data_range: str
    r2_score: Optional[Decimal] = None
    cv_mae: Optional[Decimal] = None
    cv_rmse: Optional[Decimal] = None
    observations_count: int
    artifact_path: str
    status: str
    trigger_source: str
    error_message: Optional[str] = None
    created_at: datetime
