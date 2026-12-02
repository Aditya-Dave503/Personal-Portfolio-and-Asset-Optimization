"""
High-Complexity Module Coverage Suite.

Targets complex and previously under-tested production modules:
- ml.goal_optimizer: Differential Evolution refinement, simplex weight projection, hybrid search, infeasible fallback.
- ml.optimizer: ML-driven Max Sharpe optimizer, error guards, and fallback behavior.
- ml.train_model: Production retraining orchestrator (isolated to temporary artifacts).
- ml.data_loader: Raw CSV schema validation errors.
- ml.tracking: MLflow experiment configuration helper.
"""

from pathlib import Path
import importlib
import sys
import types
import joblib
import numpy as np
import pandas as pd
import pytest

from ml import data_loader, goal_optimizer, optimizer, train_model


# ============================================================================
# 1. GOAL OPTIMIZER (Differential Evolution & Projection)
# ============================================================================

def test_project_portfolio_weights_enforces_bounds_and_simplex():
    assets = ["STOCK_A", "STOCK_B", "STOCK_C", "FUND_1", "FUND_2"]
    # Case A: All-zero input triggers uniform recovery + fund floor enforcement
    w_zero = goal_optimizer.project_portfolio_weights(
        np.zeros(5), active_assets=assets, max_stock_weight=0.20
    )
    assert np.sum(w_zero) == pytest.approx(1.0, abs=1e-6)
    assert np.all(w_zero >= 0.0)
    assert (w_zero[3] + w_zero[4]) >= goal_optimizer.MIN_FUND_ALLOCATION - 1e-6

    # Case B: Over-allocated funds (> MAX_FUND_ALLOCATION) scaled down
    w_fund_heavy = goal_optimizer.project_portfolio_weights(
        np.array([0.02, 0.02, 0.02, 0.47, 0.47]),
        active_assets=assets,
        max_stock_weight=0.20,
    )
    assert np.sum(w_fund_heavy) == pytest.approx(1.0, abs=1e-6)
    assert (w_fund_heavy[3] + w_fund_heavy[4]) <= goal_optimizer.MAX_FUND_ALLOCATION + 1e-6


def test_refine_candidate_differential_evolution_and_hybrid_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    rng = np.random.default_rng(11)
    stocks = [f"STOCK_{i}" for i in range(8)]
    funds = [f"FUND_{i}" for i in range(6)]
    cols = stocks + funds
    returns = pd.DataFrame(
        rng.normal(0.008, 0.04, size=(90, len(cols))),
        columns=cols,
    )

    candidate_alloc = {
        "STOCK_0": 0.15,
        "STOCK_1": 0.15,
        "STOCK_2": 0.15,
        "STOCK_3": 0.15,
        "FUND_0": 0.20,
        "FUND_1": 0.20,
    }
    asset_index = {c: i for i, c in enumerate(cols)}
    sampled = rng.integers(0, 90, size=(30, 12))

    refined, de_res = goal_optimizer.refine_candidate_differential_evolution(
        candidate_allocation=candidate_alloc,
        asset_returns=returns.to_numpy(),
        asset_index=asset_index,
        sampled_month_indices=sampled,
        target=500000.0,
        savings=100000.0,
        monthly=20000.0,
        max_loss=50000.0,
        max_stock_weight=0.20,
        seed=42,
    )
    assert de_res is not None
    assert sum(refined.values()) == pytest.approx(1.0, abs=1e-5)

    # Too few active assets (< MIN_PORTFOLIO_ASSETS) returns candidate untouched
    small_alloc = {"STOCK_0": 0.5, "FUND_0": 0.5}
    unchanged, res_none = goal_optimizer.refine_candidate_differential_evolution(
        small_alloc, returns.to_numpy(), asset_index, sampled, 1e5, 1e4, 1e3, 1e4, 0.2
    )
    assert unchanged == small_alloc and res_none is None

    # Full evaluate_portfolios in hybrid mode + infeasible fallback check
    monkeypatch.setattr(goal_optimizer, "NUM_CANDIDATES", 6)
    monkeypatch.setattr(goal_optimizer, "NUM_SIMULATIONS", 40)
    monkeypatch.setattr(goal_optimizer, "PROCESSED_DIR", tmp_path)

    goal_optimizer.evaluate_portfolios(
        returns=returns,
        stock_names=stocks,
        fund_names=funds,
        target=1e9,          # Unreachable target triggers infeasible fallback branch
        savings=10000.0,
        monthly=1000.0,
        years=2,
        max_loss=100.0,
        risk_score=5,
        strategy="hybrid",
        refine_top=2,
    )
    candidates_df = pd.read_csv(tmp_path / "goal_optimizer_candidates.csv")
    alloc_df = pd.read_csv(tmp_path / "goal_optimizer_allocation.csv")
    assert "differential_evolution_refined" in set(candidates_df["optimization_method"].dropna())
    assert not candidates_df["meets_goal_constraint"].any()
    assert alloc_df["weight"].sum() == pytest.approx(1.0, abs=1e-4)


# ============================================================================
# 2. LEGACY / UNIFIED OPTIMIZER MODULE (ml.optimizer)
# ============================================================================

def test_optimizer_module_indian_assets_and_validation(
    synthetic_data_dir: Path, isolated_model_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(optimizer, "MODEL_DIR", str(isolated_model_dir))
    monkeypatch.setattr(optimizer, "get_synchronized_market_data", lambda: pd.read_csv(
        synthetic_data_dir / "gold_data_unvalidated.csv"
    ))

    # Restore real get_synchronized_market_data bound to synthetic_data_dir
    from ml import indian_market_data as imd
    synced = imd.get_synchronized_market_data(synthetic_data_dir)
    monkeypatch.setattr(optimizer, "get_synchronized_market_data", lambda: synced)

    # Without saved models -> uses clean fallback priors (0.08, 0.002)
    res = optimizer.optimize_portfolio(
        investment_amount=250000.0,
        max_weight=0.50,
        max_loss_tolerance_pct=0.25,
        use_indian_assets=True,
    )
    weights = [a["weight_percent"] / 100.0 for a in res["allocations"]]
    assert sum(weights) == pytest.approx(1.0, abs=1e-3)
    assert all(0.0 <= w <= 0.50 + 1e-4 for w in weights)
    assert res["investment_amount"] == 250000.0

    # Validation guards
    with pytest.raises(ValueError, match="Investment amount must be positive"):
        optimizer.optimize_portfolio(investment_amount=-100.0)

    with pytest.raises(ValueError, match="max_weight must be between"):
        optimizer.optimize_portfolio(investment_amount=10000.0, max_weight=0.10, use_indian_assets=True)


def test_optimizer_load_ml_expected_returns_error_on_missing_series(
    isolated_model_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(optimizer, "MODEL_DIR", str(isolated_model_dir))
    joblib.dump({"residual_variance_21d": 0.001}, isolated_model_dir / "UNKNOWN_ASSET_model.joblib")
    monkeypatch.setattr(optimizer, "get_synchronized_market_data", lambda: pd.DataFrame())

    with pytest.raises(RuntimeError, match="Failed to run ML inference for UNKNOWN_ASSET"):
        optimizer.load_ml_expected_returns(["UNKNOWN_ASSET"])


# ============================================================================
# 3. PRODUCTION RETRAINING ENTRY POINT (ml.train_model)
# ============================================================================

def test_train_model_retrain_all_production_models_isolated(
    synthetic_data_dir: Path, isolated_model_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    monkeypatch.setattr(train_model, "resolve_data_directory", lambda: synthetic_data_dir)
    train_model.retrain_all_production_models()

    out = capsys.readouterr().out
    assert "All production model artifacts successfully serialized!" in out
    assert (isolated_model_dir / "risk_profiling_model.joblib").exists()
    for asset in ["NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"]:
        assert (isolated_model_dir / f"{asset}_model.joblib").exists()


# ============================================================================
# 4. DATA LOADER VALIDATION & TRACKING MODULE
# ============================================================================

def test_data_loader_missing_columns_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bad_eq = pd.DataFrame({"date": ["2024-01-01"], "symbol": ["TCS"]})
    bad_eq.to_csv(tmp_path / "equity_daily_returns_nifty50.csv", index=False)

    bad_mf = pd.DataFrame({"date": ["2024-01-01"], "scheme_code": ["1001"]})
    bad_mf.to_csv(tmp_path / "mutual_fund_nav_returns.csv", index=False)

    bad_gsec = pd.DataFrame({"date": ["2024-01-01"]})
    bad_gsec.to_csv(tmp_path / "india_10y_gsec_yield_changes.csv", index=False)

    monkeypatch.setattr(data_loader, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="Equity CSV missing columns"):
        data_loader.load_equity_data()
    with pytest.raises(ValueError, match="Mutual fund CSV missing columns"):
        data_loader.load_mutual_fund_data()
    with pytest.raises(ValueError, match="G-Sec CSV missing columns"):
        data_loader.load_gsec_yields()


def test_tracking_setup_mlflow_with_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = []
    fake_mlflow = types.SimpleNamespace(
        set_tracking_uri=lambda uri: calls.append(("uri", uri)),
        get_experiment_by_name=lambda name: None,
        create_experiment=lambda name, artifact_location: "exp_42",
        set_experiment=lambda name: calls.append(("set_exp", name)),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    sys.modules.pop("ml.tracking", None)
    tracking = importlib.import_module("ml.tracking")

    monkeypatch.setattr(tracking, "MLFLOW_DIR", tmp_path / "mlruns")
    exp_id = tracking.setup_mlflow()
    assert exp_id == "exp_42"
    assert ("set_exp", tracking.EXPERIMENT_NAME) in calls
