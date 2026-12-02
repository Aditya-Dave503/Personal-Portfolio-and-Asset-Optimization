from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import pytest

from core.config import settings
from ml import ml_engine, risk_profiler
from models.holding import Holding
from models.market_data import DailyAssetPrice
from models.mlops_data import AutomationSettings, ModelArtifact, ModelTrainingRun
from models.user import User
from services import market_data_ingestion as mdi
from services import mlops_automation as ma


def _auth_headers(client, email: str | None = None):
    user_email = email or f"mlops_{uuid.uuid4().hex[:8]}@example.com"
    password = "StrongPassword123!"
    reg = client.post("/api/v1/auth/register", json={"email": user_email, "password": password})
    assert reg.status_code == 201
    login = client.post("/api/v1/auth/login", json={"email": user_email, "password": password})
    assert login.status_code == 200
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, user_email


def _seed_synthetic_csvs(raw_dir: Path, n_days: int = 320):
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    dstrs = [d.strftime("%Y-%m-%d") for d in dates]

    p = 1000.0
    eq_rows = []
    for d in dstrs:
        p *= 1.0 + rng.normal(0.0005, 0.01)
        eq_rows.append({"date": d, "symbol": "TCS.NS", "adjusted_close": round(p, 4)})
    pd.DataFrame(eq_rows).to_csv(raw_dir / "equity_daily_returns_nifty50.csv", index=False)

    n = 50.0
    mf_rows = []
    for d in dstrs:
        n *= 1.0 + rng.normal(0.0004, 0.008)
        mf_rows.append({"date": d, "scheme_code": "1001", "nav": round(n, 4)})
    pd.DataFrame(mf_rows).to_csv(raw_dir / "mutual_fund_nav_returns.csv", index=False)

    g = 60000.0
    gold_rows = []
    for d in dstrs:
        g *= 1.0 + rng.normal(0.0003, 0.007)
        gold_rows.append({"Date": d, "Adj Close": round(g, 2)})
    pd.DataFrame(gold_rows).to_csv(raw_dir / "gold_data_unvalidated.csv", index=False)

    y = 7.0
    gsec_rows = []
    for d in dstrs:
        dy = rng.normal(0.0, 0.01)
        y = float(np.clip(y + dy, 5.5, 8.5))
        gsec_rows.append({"date": d, "yield_pct": round(y, 4), "yield_change_bps": round(dy * 100, 2)})
    pd.DataFrame(gsec_rows).to_csv(raw_dir / "india_10y_gsec_yield_changes.csv", index=False)


def test_mlops_settings_toggle_and_auth(client, monkeypatch):
    assert client.get("/api/v1/mlops/settings").status_code == 401

    user_headers, user_email = _auth_headers(client)
    res = client.get("/api/v1/mlops/settings", headers=user_headers)
    assert res.status_code == 200
    body = res.json()
    assert body["auto_update_enabled"] is False
    assert body["interval_hours"] == 24
    assert body["last_status"] == "IDLE"
    assert body["next_run_at"] is None
    assert body["can_manage"] is False

    # Regular users cannot toggle settings or trigger manual retraining
    assert (
        client.patch(
            "/api/v1/mlops/settings",
            json={"auto_update_enabled": True},
            headers=user_headers,
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/v1/mlops/sync-and-train",
            json={"run_sync": False},
            headers=user_headers,
        ).status_code
        == 403
    )

    # Allowlisted admin email can manage settings
    monkeypatch.setattr(settings, "MLOPS_ADMIN_EMAILS", user_email)
    admin_get = client.get("/api/v1/mlops/settings", headers=user_headers)
    assert admin_get.status_code == 200
    assert admin_get.json()["can_manage"] is True

    on = client.patch(
        "/api/v1/mlops/settings",
        json={"auto_update_enabled": True, "interval_hours": 12},
        headers=user_headers,
    )
    assert on.status_code == 200
    assert on.json()["auto_update_enabled"] is True
    assert on.json()["interval_hours"] == 12
    assert on.json()["next_run_at"] is not None

    off = client.patch(
        "/api/v1/mlops/settings",
        json={"auto_update_enabled": False},
        headers=user_headers,
    )
    assert off.status_code == 200
    assert off.json()["auto_update_enabled"] is False
    assert off.json()["next_run_at"] is None

    bad = client.patch("/api/v1/mlops/settings", json={"interval_hours": 0}, headers=user_headers)
    assert bad.status_code == 422


def test_cron_secret_respects_toggle_and_blocks_invalid_secret(client, monkeypatch):
    monkeypatch.setattr(settings, "CRON_SECRET", "super-secret-cron")

    bad_cron = client.post("/api/v1/mlops/sync-and-train", headers={"X-Cron-Secret": "wrong"})
    assert bad_cron.status_code == 401

    # Auto-update defaults to OFF so scheduled cron hits must skip cleanly
    skipped = client.post(
        "/api/v1/mlops/sync-and-train",
        json={"run_sync": True},
        headers={"X-Cron-Secret": "super-secret-cron"},
    )
    assert skipped.status_code == 200
    assert skipped.json()["status"] == "SKIPPED"


def test_ingest_market_data_live_sync_retrain_artifacts_and_holdings(
    client, isolated_db, tmp_path, monkeypatch
):
    raw_dir = tmp_path / "raw"
    model_dir = tmp_path / "saved_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    _seed_synthetic_csvs(raw_dir, n_days=320)

    monkeypatch.setattr(ml_engine, "MODEL_DIR", model_dir)
    monkeypatch.setattr(ma, "MODEL_DIR", model_dir)
    monkeypatch.setattr(risk_profiler, "MODEL_DIR", model_dir)
    monkeypatch.setattr(risk_profiler, "MODEL_PATH", model_dir / "risk_profiling_model.joblib")
    monkeypatch.setattr(ma, "RISK_MODEL_PATH", model_dir / "risk_profiling_model.joblib")
    monkeypatch.setattr(mdi, "resolve_data_directory", lambda: raw_dir)

    # Mock incremental yfinance live bars after CSV range (320 bdays from 2024-01-01 -> ~2025-03-21)
    def fake_yf_series(ticker, start_date, end_date):
        dates = pd.bdate_range("2025-03-20", periods=4)
        vals = [100.0, 102.0, 104.04, 105.0] if ticker == "^NSEI" else [50.0, 50.5, 51.0, 51.2]
        return pd.Series(vals, index=dates)

    monkeypatch.setattr(mdi, "_fetch_yfinance_series", fake_yf_series)

    # Seed user + holding updated before the new live dates
    headers, admin_email = _auth_headers(client)
    monkeypatch.setattr(settings, "MLOPS_ADMIN_EMAILS", admin_email)
    user = isolated_db.query(User).first()
    holding = Holding(
        user_id=user.id,
        asset_code="NIFTY_EQUITIES",
        asset_class="Equities",
        instrument_name="Nifty 50 Index",
        quantity=Decimal("10.0"),
        purchase_value=Decimal("10000.00"),
        current_value=Decimal("10000.00"),
        created_at=datetime(2025, 3, 21, tzinfo=timezone.utc),
        updated_at=datetime(2025, 3, 21, tzinfo=timezone.utc),
    )
    isolated_db.add(holding)
    isolated_db.commit()

    monkeypatch.setattr(settings, "CRON_SECRET", "cron-ok")
    client.patch("/api/v1/mlops/settings", json={"auto_update_enabled": True}, headers=headers)

    # Global sync without update_holdings=True leaves user-saved Holding.current_value untouched
    resp = client.post(
        "/api/v1/mlops/sync-and-train",
        json={"force_retrain": True, "fetch_live": True, "run_sync": True},
        headers={"X-Cron-Secret": "cron-ok"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "COMPLETED"
    assert data["total_models_trained"] == 4
    assert data["holdings_updated"] == 0
    assert data["ingested"]["NIFTY_EQUITIES"] > 319

    isolated_db.refresh(holding)
    assert holding.current_value == Decimal("10000.00")

    # Explicit opt-in update_holdings=True updates stale holding valuations
    opt_in_resp = client.post(
        "/api/v1/mlops/sync-and-train",
        json={"force_retrain": False, "fetch_live": False, "run_sync": True, "update_holdings": True},
        headers={"X-Cron-Secret": "cron-ok"},
    )
    assert opt_in_resp.status_code == 200
    assert opt_in_resp.json()["holdings_updated"] == 1
    isolated_db.refresh(holding)
    assert holding.current_value > Decimal("10000.00")

    # Verify audit logs & DB artifacts were persisted
    runs = isolated_db.query(ModelTrainingRun).all()
    assert len(runs) == 8  # 4 assets x 2 sync runs
    assert all(r.status == "SUCCESS" and r.trigger_source == "cron" for r in runs)

    artifacts = isolated_db.query(ModelArtifact).all()
    assert len(artifacts) == 5  # 4 assets + RISK_PROFILER

    # Verify artifact restoration recovers wiped local directory
    for p in model_dir.glob("*.joblib"):
        p.unlink()
    restored = ma.restore_artifacts_from_db(isolated_db)
    assert restored == 5
    assert (model_dir / "NIFTY_EQUITIES_model.joblib").exists()

    # Verify /mlops/runs endpoint returns logged entries
    runs_resp = client.get("/api/v1/mlops/runs?limit=5", headers=headers)
    assert runs_resp.status_code == 200
    assert len(runs_resp.json()) == 5
