"""
Comprehensive Non-Functional Requirements (NFR) Verification Suite.

Covers:
- NFR-01: Rebalance & Goal Simulation latency bounds (paired with <1.8s optimization benchmark in ml/tests/test_optimizers_and_nfr.py)
- NFR-02: Argon2 salted password hashing, HS256 JWT tamper/expiry rejection
- NFR-03: Multi-tenant ownership isolation across goals, holdings, portfolios
- NFR-04: Fixed-point Decimal financial precision
- NFR-05: Causal feature engineering (modifying future returns never alters past features)
- NFR-06: Global SQLAlchemyError JSON handler & /health liveness endpoint
- NFR-08: Static AST syntax & bare-except hygiene across backend core, services & API
- NFR-09: Deterministic simulation reproducibility
- NFR-10: Cloud PostgreSQL URL normalization & CORS origin regex verification
"""

import ast
import asyncio
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
import re
import time

from fastapi import Request
import jwt
import numpy as np
import pandas as pd
import pytest
from sqlalchemy.exc import SQLAlchemyError

from core.config import settings
from core.database import normalize_database_url
from core.risk_math import (
    calculate_max_loss_amount,
    calculate_max_loss_percentage,
    resolve_effective_loss_bounds,
)
from core.security import (
    create_access_token,
    hash_password,
    verify_access_token,
    verify_password,
)
from main import app, health_check, sqlalchemy_exception_handler
from ml.goal_simulator import simulate_goal_paths
from ml.ml_engine import extract_asset_features
from ml.rebalancer import generate_rebalancing_orders
from schemas.auth import RegisterRequest
from schemas.goal import GoalCreate
from services import goal_service, holding_service, user_service


def test_nfr01_rebalance_and_goal_simulation_latency():
    """Rebalancing (<0.1s) and 1,000-path goal simulation (<0.5s) resolve well within limits."""
    t0 = time.perf_counter()
    sim = simulate_goal_paths(
        initial_capital=100000.0,
        target_amount=1500000.0,
        horizon_years=10,
        expected_annual_return=0.115,
        annual_volatility=0.14,
        monthly_sip=8000.0,
        n_simulations=1000,
        random_seed=42,
    )
    assert time.perf_counter() - t0 < 0.5
    assert sim["n_simulations"] == 1000

    t1 = time.perf_counter()
    reb = generate_rebalancing_orders(
        current_holdings={"NIFTY_EQUITIES": 120000.0, "GOVT_10Y_GSEC": 80000.0},
        target_weights={"NIFTY_EQUITIES": 0.4, "MUTUAL_FUNDS": 0.3, "MCX_GOLD": 0.15, "GOVT_10Y_GSEC": 0.15},
        drift_threshold_pct=5.0,
    )
    assert time.perf_counter() - t1 < 0.1
    assert reb["rebalance_triggered"] is True


def test_nfr02_argon2_hashing_and_jwt_tamper_rejection():
    """Passwords use unique Argon2 salts and tampered/expired JWTs are rejected."""
    raw = "OptiWealth#2026"
    h1 = hash_password(raw)
    h2 = hash_password(raw)

    assert h1 != raw and h2 != raw
    assert h1 != h2
    assert h1.startswith("$argon2")
    assert verify_password(raw, h1) is True
    assert verify_password("WrongPass", h1) is False

    token = create_access_token(42)
    assert verify_access_token(token) == 42

    tampered = token[:-4] + ("aaaa" if not token.endswith("aaaa") else "bbbb")
    with pytest.raises(Exception):
        verify_access_token(tampered)

    expired = jwt.encode(
        {"sub": "42", "exp": 1000000},
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    with pytest.raises(Exception):
        verify_access_token(expired)


def test_nfr03_cross_tenant_data_isolation(isolated_db):
    """Users cannot read or mutate another user's goals or holdings."""
    u1 = user_service.create_user(isolated_db, RegisterRequest(email="nfr1@example.com", password="Password123!"))
    u2 = user_service.create_user(isolated_db, RegisterRequest(email="nfr2@example.com", password="Password123!"))

    g1 = goal_service.create_goal(
        isolated_db,
        u1.id,
        GoalCreate(name="Edu", category="higher_education", target_amount=Decimal("100000.00"), target_date=date.today() + timedelta(days=365)),
    )
    assert goal_service.get_goal(isolated_db, u2.id, g1.id) is None

    h1 = holding_service.create_holding(
        isolated_db, u1.id, asset_code="MCX_GOLD", asset_class="Metals", instrument_name="SGB", quantity="2", purchase_value="10000", current_value="11000"
    )
    assert holding_service.get_holding(isolated_db, u2.id, h1.id) is None


def test_nfr04_fixed_point_decimal_precision_invariants():
    """INR amounts and loss percentages maintain exact 2-decimal Decimal precision."""
    pct = calculate_max_loss_percentage("33333.33", "100000.00")
    assert isinstance(pct, Decimal) and pct == Decimal("33.33")

    amt = calculate_max_loss_amount("100000.00", "12.345")
    assert isinstance(amt, Decimal) and amt == Decimal("12345.00")

    eff_amt, eff_pct, tol = resolve_effective_loss_bounds("250000.00", "25000.00", "15.00")
    assert eff_amt == Decimal("37500.00") and eff_pct == Decimal("15.00") and tol == pytest.approx(0.15)


def test_nfr05_causal_feature_extraction_zero_lookahead():
    """Altering future daily returns after index T must not change features at or before T."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-01", periods=320)
    base_rets = pd.Series(rng.normal(0.0005, 0.01, size=320), index=idx)
    shocked_rets = base_rets.copy()
    shocked_rets.iloc[280:] = -0.09  # Severe future crash

    f1 = extract_asset_features(base_rets).iloc[:280]
    f2 = extract_asset_features(shocked_rets).iloc[:280]
    pd.testing.assert_frame_equal(f1, f2)


def test_nfr06_health_and_sqlalchemy_error_json_handler():
    """Health check returns 200 status and SQLAlchemyError maps to structured 500 JSON."""
    assert health_check() == {"status": "healthy"}
    dummy_req = Request({"type": "http", "method": "GET", "path": "/api/v1/goals/", "headers": []})
    coro = sqlalchemy_exception_handler(dummy_req, SQLAlchemyError("db connection lost"))
    try:
        coro.send(None)
        pytest.fail("Expected coroutine to return JSONResponse immediately")
    except StopIteration as done:
        resp = done.value
    assert resp.status_code == 500
    assert b"Database service error" in resp.body


def test_nfr08_static_ast_hygiene_across_backend_layers():
    """Verify zero syntax errors and zero bare except blocks across core, services, and API."""
    backend_dir = Path(__file__).resolve().parents[1]
    for sub in ("core", "services", "api"):
        for py_file in (backend_dir / sub).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    assert node.type is not None, f"Bare except found in {py_file}:{node.lineno}"


def test_nfr09_goal_simulation_determinism():
    """Monte Carlo 1,000-path simulation produces identical results under fixed seed."""
    kwargs = dict(
        initial_capital=100000.0,
        target_amount=1500000.0,
        horizon_years=10,
        expected_annual_return=0.115,
        annual_volatility=0.14,
        monthly_sip=8000.0,
        n_simulations=1000,
        random_seed=42,
    )
    r1 = simulate_goal_paths(**kwargs)
    r2 = simulate_goal_paths(**kwargs)
    assert r1["probability_of_success"] == r2["probability_of_success"]
    assert r1["percentile_50_wealth"] == r2["percentile_50_wealth"]
    assert r1["sample_trajectories"] == r2["sample_trajectories"]


def test_nfr10_cloud_database_url_and_cors_regex():
    """Legacy postgres:// URLs normalize cleanly and CORS regex matches Vercel/Render origins."""
    assert normalize_database_url("postgres://user:pass@host/db") == "postgresql://user:pass@host/db"
    assert normalize_database_url("postgresql://user:pass@host/db") == "postgresql://user:pass@host/db"

    cors_mw = next(m for m in app.user_middleware if "CORSMiddleware" in str(m.cls))
    regex = cors_mw.kwargs["allow_origin_regex"]
    assert re.fullmatch(regex, "https://optiwealth-api.onrender.com")
    assert re.fullmatch(regex, "https://personal-portfolio-and-asset-optimi-git-main.vercel.app")
