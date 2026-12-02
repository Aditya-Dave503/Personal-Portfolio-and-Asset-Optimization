"""
System-Level Use-Case Scenario & Acceptance Test Suite.

Maps directly to documented Use-Case Scenarios in tests/TEST_PLAN.md:
- UC-1 / UC-4: End-to-end Portfolio Optimization (Basic Flow + Alternate VaR Fallback + Error Flows)
- API Service Contract Verification: Ensures run_pipeline() outputs satisfy every
  downstream validation rule enforced by backend/services/portfolio_service.py.
- UC-5 / UC-6: Integrated Goal Simulation, Inflation Discounting, Crisis Stress-Test, and Rebalancing.
"""

from decimal import Decimal
from pathlib import Path
import pytest

from ml import (
    crisis_simulator,
    goal_simulator,
    inflation_calculator,
    pipeline,
    rebalancer,
)


def _assert_backend_portfolio_service_contract(result: dict, expected_amount: float, expected_risk_score: int):
    """
    Mirrors the exact validation rules of backend/services/portfolio_service._validate_ml_result()
    to verify system-level compatibility across the ML <-> API boundary (Principle 7).
    """
    required_fields = {
        "investment_amount",
        "risk_score",
        "method",
        "expected_annual_return_pct",
        "expected_annual_volatility_pct",
        "sharpe_ratio",
        "value_at_risk_1m_95pct",
        "value_at_risk_1m_99pct",
        "conditional_var_1m_95pct",
        "var_99_constraint_status",
        "allocations",
    }
    assert required_fields.issubset(result.keys())
    assert Decimal(str(result["investment_amount"])) == Decimal(str(round(expected_amount, 2)))
    assert result["risk_score"] == expected_risk_score
    assert result["var_99_constraint_status"] in {"SATISFIED", "VIOLATED (Needs More G-Sec)"}

    supported_assets = {"NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"}
    total_w = Decimal("0")
    total_amt = Decimal("0")
    inv_dec = Decimal(str(round(expected_amount, 2)))

    for alloc in result["allocations"]:
        assert alloc["asset_code"] in supported_assets
        w = Decimal(str(alloc["weight_percent"]))
        amt = Decimal(str(alloc["allocated_amount"]))
        assert Decimal("0") <= w <= Decimal("100")
        assert amt >= Decimal("0")
        expected_amt = (inv_dec * w / Decimal("100")).quantize(Decimal("0.01"))
        assert abs(amt - expected_amt) <= Decimal("0.05")
        total_w += w
        total_amt += amt

    assert abs(total_w - Decimal("100")) <= Decimal("0.05")
    assert abs(total_amt - inv_dec) <= Decimal("0.05")


def test_uc4_basic_flow_and_api_service_contract_across_modes(
    synthetic_data_dir: Path, isolated_model_dir: Path
):
    """UC-4 Basic Flow: User with demographic profile optimizes across all supported modes."""
    for mode in ("black_litterman", "max_sharpe", "min_variance"):
        res = pipeline.run_pipeline(
            investment_amount=750000.55,
            age=34,
            investment_horizon_years=15,
            savings_to_income_ratio=0.55,
            max_loss_tolerance_pct=0.25,
            optimization_mode=mode,
            retrain=True,
            data_dir_str=str(synthetic_data_dir),
        )
        assert res["var_99_constraint_status"] == "SATISFIED"
        _assert_backend_portfolio_service_contract(res, 750000.55, res["risk_score"])


def test_uc4_alternate_flow_strict_var_triggers_violation_status(
    synthetic_data_dir: Path, isolated_model_dir: Path
):
    """UC-4 Alternate Flow: Impossible VaR tolerance triggers fallback and explicit VIOLATED status."""
    res = pipeline.run_pipeline(
        investment_amount=500000.0,
        explicit_risk_score=9,
        max_loss_tolerance_pct=0.001,
        optimization_mode="black_litterman",
        retrain=True,
        data_dir_str=str(synthetic_data_dir),
    )
    assert "VIOLATED" in res["var_99_constraint_status"]
    _assert_backend_portfolio_service_contract(res, 500000.0, 9)


def test_uc4_error_flow_invalid_inputs_rejected():
    """UC-4 Error Flow: Invalid capital or out-of-range risk score fails cleanly before execution."""
    with pytest.raises(ValueError):
        pipeline.run_pipeline(investment_amount=-1000.0)
    with pytest.raises(ValueError):
        pipeline.run_pipeline(investment_amount=100000.0, explicit_risk_score=99)


def test_uc5_uc6_acceptance_journey_goal_inflation_crisis_and_rebalance(
    synthetic_data_dir: Path, isolated_model_dir: Path
):
    """
    Acceptance Journey: Optimize portfolio -> check real inflation-adjusted wealth ->
    simulate goal attainment -> stress-test crisis drawdown -> generate drift rebalancing orders.
    """
    res = pipeline.run_pipeline(
        investment_amount=1000000.0,
        explicit_risk_score=5,
        max_loss_tolerance_pct=0.20,
        optimization_mode="black_litterman",
        retrain=True,
        data_dir_str=str(synthetic_data_dir),
    )
    target_weights = {a["asset_code"]: a["weight_percent"] / 100.0 for a in res["allocations"]}

    # 1. Inflation-adjusted real return check
    real_summary = inflation_calculator.adjust_portfolio_for_inflation(
        nominal_expected_return=res["expected_annual_return_pct"] / 100.0,
        current_wealth=1000000.0,
        horizon_years=10,
        cpi_inflation_rate=0.055,
    )
    assert real_summary["real_terminal_wealth_inr"] < real_summary["nominal_terminal_wealth_inr"]

    # 2. Stochastic Goal Attainment simulation
    sim = goal_simulator.simulate_goal_paths(
        initial_capital=1000000.0,
        target_amount=2200000.0,
        horizon_years=10,
        expected_annual_return=max(res["expected_annual_return_pct"] / 100.0, 0.06),
        annual_volatility=max(res["expected_annual_volatility_pct"] / 100.0, 0.05),
        monthly_sip=5000.0,
        n_simulations=500,
        random_seed=42,
    )
    assert 0.0 <= sim["probability_of_success"] <= 1.0
    assert sim["percentile_10_wealth"] <= sim["percentile_50_wealth"] <= sim["percentile_90_wealth"]

    # 3. Crisis stress-testing check on synthetic COVID window
    import pandas as pd
    dates = pd.bdate_range("2020-01-01", "2020-06-01")
    crisis_df = pd.DataFrame({
        "NIFTY_EQUITIES": [-0.01 if i % 2 == 0 else 0.002 for i in range(len(dates))],
        "MUTUAL_FUNDS": [-0.008 if i % 2 == 0 else 0.002 for i in range(len(dates))],
        "MCX_GOLD": [0.002] * len(dates),
        "GOVT_10Y_GSEC": [0.0003] * len(dates),
    }, index=dates)
    stress = crisis_simulator.simulate_crisis_event(
        portfolio_weights=target_weights,
        crisis_key="2020_COVID",
        local_market_df=crisis_df,
    )
    assert stress["portfolio_max_drawdown_pct"] < stress["benchmark_max_drawdown_pct"]

    # 4. Simulated equity rally causes drift -> self-financing rebalancing orders
    drifted_holdings = {
        a["asset_code"]: a["allocated_amount"] * (1.35 if a["asset_code"] == "NIFTY_EQUITIES" else 0.90)
        for a in res["allocations"]
    }
    orders = rebalancer.generate_rebalancing_orders(
        current_holdings=drifted_holdings,
        target_weights=target_weights,
        drift_threshold_pct=5.0,
    )
    assert orders["rebalance_triggered"] is True
    assert orders["orders_count"] >= 1
