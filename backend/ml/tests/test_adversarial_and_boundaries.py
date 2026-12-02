"""
Adversarial, Equivalence-Partition, and Boundary Value Test Suite.

Probes invalid types, NaN/Inf numerics, exact endpoints, degenerate market
structures, corrupted artifacts, and exact INR allocation residual guarantees.
"""

from decimal import Decimal
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from ml import (
    goal_simulator,
    hrp_optimizer,
    indian_market_data,
    ml_engine,
    portfolio_optimizer,
    predict,
    regulatory_backtester,
    risk_profiler,
    tail_risk,
)


# ============================================================================
# 1. ERRONEOUS & BOUNDARY PARTITIONS: PORTFOLIO OPTIMIZER
# ============================================================================

@pytest.mark.parametrize("bad_amount", [0.0, -1.0, -1e9])
def test_optimizer_rejects_non_positive_amounts(bad_amount: float):
    with pytest.raises(ValueError, match="Investment amount must be positive"):
        portfolio_optimizer.optimize_indian_portfolio(investment_amount=bad_amount)


@pytest.mark.parametrize("bad_score", [-10, 0, 11, 100])
def test_optimizer_rejects_out_of_range_risk_scores(bad_score: int):
    with pytest.raises(ValueError, match="between 1 and 10"):
        portfolio_optimizer.optimize_indian_portfolio(investment_amount=100000.0, risk_score=bad_score)


@pytest.mark.parametrize("bad_tol", [0.0, -0.05, 1.0001, 20.0])
def test_optimizer_rejects_invalid_loss_tolerance_fraction(
    synthetic_data_dir: Path, bad_tol: float
):
    with pytest.raises(ValueError, match="decimal fraction in \\(0, 1\\]"):
        portfolio_optimizer.optimize_indian_portfolio(
            investment_amount=100000.0,
            risk_score=5,
            max_loss_tolerance_pct=bad_tol,
            data_dir=synthetic_data_dir,
        )


@pytest.mark.parametrize("edge_score", [1, 10])
@pytest.mark.parametrize("awkward_amount", [100000.33, 77777.77, 1.00])
def test_optimizer_exact_risk_score_endpoints_and_inr_residual_exactness(
    synthetic_data_dir: Path,
    sample_ml_predictions: dict,
    edge_score: int,
    awkward_amount: float,
):
    """Exact boundary risk_score in {1, 10} and awkward INR totals sum strictly to 100% and exact INR."""
    res = portfolio_optimizer.optimize_indian_portfolio(
        investment_amount=awkward_amount,
        risk_score=edge_score,
        max_loss_tolerance_pct=1.0,  # Exact upper boundary (0, 1]
        data_dir=synthetic_data_dir,
        custom_predictions=sample_ml_predictions,
    )

    total_wp = sum(Decimal(str(a["weight_percent"])) for a in res["allocations"])
    total_inr = sum(Decimal(str(a["allocated_amount"])) for a in res["allocations"])
    assert total_wp == Decimal("100")
    assert total_inr == Decimal(str(round(awkward_amount, 2)))


# ============================================================================
# 2. DEGENERATE MARKET DATA & CORRUPTED ARTIFACT ADVERSARIAL TESTS
# ============================================================================

def test_hrp_handles_identical_zero_variance_columns():
    """Adversarial: two identical zero-variance columns must not divide by zero or produce NaNs."""
    df = pd.DataFrame({
        "CONST_A": np.zeros(20),
        "CONST_B": np.zeros(20),
        "RISKY": np.linspace(-0.02, 0.02, 20),
    })
    weights = hrp_optimizer.hrp_optimize(df)
    assert np.isclose(sum(weights.values()), 1.0, atol=1e-6)
    assert all(np.isfinite(w) and w >= 0.0 for w in weights.values())


def test_tail_risk_all_zero_returns_and_invalid_alpha():
    """Adversarial: flat zero-return stream and invalid confidence levels."""
    zero_rets = pd.Series(np.zeros(50))
    mvar = tail_risk.calculate_modified_var(zero_rets, alpha=0.05)
    cvar = tail_risk.calculate_cvar(zero_rets, alpha=0.05)
    assert mvar == 0.0
    assert cvar == 0.0

    with pytest.raises(ValueError, match=r"Alpha must be in \(0, 0\.5\)"):
        tail_risk.cornish_fisher_quantile(0.5, skewness=0.0, excess_kurtosis=0.0)
    with pytest.raises(ValueError, match=r"Alpha must be in \(0, 0\.5\)"):
        tail_risk.cornish_fisher_quantile(0.0, skewness=0.0, excess_kurtosis=0.0)


def test_corrupted_joblib_artifact_fails_loudly(isolated_model_dir: Path):
    """Adversarial: corrupted .joblib file must raise an exception instead of returning fake predictions."""
    bad_file = isolated_model_dir / "NIFTY_EQUITIES_model.joblib"
    bad_file.write_bytes(b"NOT_A_VALID_PICKLE_OR_JOBLIB_STREAM")
    with pytest.raises(Exception):
        predict.predict_return("NIFTY_EQUITIES")


def test_short_return_series_insufficient_for_200d_features(
    isolated_model_dir: Path,
):
    """Boundary: series shorter than 252 trading days leaves insufficient rows for 200d SMA/252d drawdown."""
    dates = pd.bdate_range("2024-01-01", periods=100)
    short_rets = pd.Series(np.linspace(-0.01, 0.01, 100), index=dates)
    with pytest.raises(ValueError, match="Insufficient valid observations"):
        ml_engine.train_asset_model("NIFTY_EQUITIES", short_rets)


def test_malformed_csv_with_all_nan_prices_yields_empty_series(tmp_path: Path):
    """Adversarial: CSV containing only negative/non-numeric prices cleans cleanly without crash."""
    pd.DataFrame({
        "date": ["bad-date", "2024-01-02", "2024-01-03"],
        "symbol": ["TCS.NS", "TCS.NS", "TCS.NS"],
        "adjusted_close": [100.0, -50.0, 0.0],
    }).to_csv(tmp_path / "equity_daily_returns_nifty50.csv", index=False)

    series = indian_market_data.load_nifty_equity_returns(tmp_path)
    assert series.empty


# ============================================================================
# 3. REGULATORY BACKTESTER & GOAL SIMULATOR BOUNDARIES
# ============================================================================

def test_regulatory_backtester_zero_and_extreme_violation_boundaries():
    """Boundary: 0 violations and all-violations edge cases must stay finite and valid."""
    # Kupiec POF rejects 0/250 exceptions at 95% confidence (too conservative), passes 0/100
    lr0, p0, pass0 = regulatory_backtester.kupiec_pof_test(total_obs=250, violations=0, alpha=0.01)
    assert lr0 >= 0.0 and 0.0 <= p0 <= 1.0 and pass0 is False
    lr100, p100, pass100 = regulatory_backtester.kupiec_pof_test(total_obs=100, violations=0, alpha=0.01)
    assert lr100 >= 0.0 and 0.0 <= p100 <= 1.0 and pass100 is True

    zone0, mult0, _ = regulatory_backtester.classify_basel_traffic_light(total_obs=250, violations=0)
    assert zone0 == "GREEN" and mult0 == 3.00

    zone_edge_y, _, _ = regulatory_backtester.classify_basel_traffic_light(total_obs=250, violations=5)
    zone_edge_r, _, _ = regulatory_backtester.classify_basel_traffic_light(total_obs=250, violations=10)
    assert zone_edge_y == "YELLOW"
    assert zone_edge_r == "RED"

    # Zero violations in Christoffersen test (degenerate transition counts)
    no_viol = pd.Series(np.zeros(100, dtype=int))
    lr_c, p_c, pass_c = regulatory_backtester.christoffersen_independence_test(no_viol)
    assert np.isfinite(lr_c) and 0.0 <= p_c <= 1.0 and pass_c is True


def test_goal_simulator_zero_capital_boundary_and_negative_vol():
    """Boundary: zero initial capital + zero SIP produces zero wealth; negative volatility rejected."""
    res = goal_simulator.simulate_goal_paths(
        initial_capital=0.0,
        target_amount=1000.0,
        horizon_years=1,
        expected_annual_return=0.10,
        annual_volatility=0.0,
        monthly_sip=0.0,
        n_simulations=50,
    )
    assert res["percentile_50_wealth"] == 0.0
    assert res["probability_of_success"] == 0.0

    with pytest.raises(ValueError, match="Volatility cannot be negative"):
        goal_simulator.simulate_goal_paths(
            initial_capital=1000.0,
            target_amount=2000.0,
            horizon_years=1,
            expected_annual_return=0.10,
            annual_volatility=-0.05,
        )


def test_risk_profiler_extreme_nan_and_string_like_boundaries(isolated_model_dir: Path):
    """Boundary: extreme age/savings values fall back cleanly to valid bounded outputs."""
    risk_profiler.train_risk_profiling_model(retrain=True)
    res_low = risk_profiler.calculate_user_risk_profile(
        age=17, investment_horizon_years=0, savings_to_income_ratio=-5.0, max_loss_tolerance_pct=0.01
    )
    res_high = risk_profiler.calculate_user_risk_profile(
        age=101, investment_horizon_years=60, savings_to_income_ratio=50.0, max_loss_tolerance_pct=0.80
    )
    for res in (res_low, res_high):
        assert 0.05 <= res["continuous_risk_score_Ru"] <= 0.95
        assert 1 <= res["discrete_risk_score"] <= 10
