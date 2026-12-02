"""
Portfolio Drift Detection & Smart Rebalancing Tests
Verifies drift metric, self-financing invariant, order generation, boundaries, and error handling.
"""
import pytest
from ml.rebalancer import calculate_portfolio_drift, generate_rebalancing_orders


def test_rebalancing_self_financing_invariant():
    """Fundamental Invariant: Sum of buy orders must equal sum of sell orders (net cash impact == 0)."""
    holdings = {
        "NIFTY_EQUITIES": 300000.0,  # 60%
        "MUTUAL_FUNDS": 100000.0,    # 20%
        "MCX_GOLD": 50000.0,         # 10%
        "GOVT_10Y_GSEC": 50000.0,    # 10%
    }
    targets = {
        "NIFTY_EQUITIES": 0.40,
        "MUTUAL_FUNDS": 0.30,
        "MCX_GOLD": 0.15,
        "GOVT_10Y_GSEC": 0.15,
    }

    plan = calculate_portfolio_drift(holdings, targets, threshold_pct=5.0)

    assert plan.total_portfolio_value == 500000.0
    assert plan.rebalance_recommended is True
    assert abs(plan.net_cash_impact) <= 1.0
    # Verify dict-like alias access on RebalancePlan
    assert plan["total_portfolio_value_inr"] == 500000.0
    assert plan["rebalance_triggered"] is True
    assert plan["total_drift_pct"] == plan.total_absolute_drift_pct
    assert plan["max_drift_pct"] == plan.max_drift_pct


def test_drift_below_and_at_exact_threshold_boundary():
    """Below threshold (<5%) does not trigger; exact equality (==5%) triggers rebalance."""
    targets = {
        "NIFTY_EQUITIES": 0.40,
        "MUTUAL_FUNDS": 0.30,
        "MCX_GOLD": 0.15,
        "GOVT_10Y_GSEC": 0.15,
    }
    holdings_below = {
        "NIFTY_EQUITIES": 41000.0,
        "MUTUAL_FUNDS": 29000.0,
        "MCX_GOLD": 15000.0,
        "GOVT_10Y_GSEC": 15000.0,
    }
    plan_below = calculate_portfolio_drift(holdings_below, targets, threshold_pct=5.0)
    assert plan_below.max_drift_pct == 1.0
    assert plan_below.rebalance_recommended is False

    holdings_exact = {
        "NIFTY_EQUITIES": 45000.0,  # +5.0% exact drift
        "MUTUAL_FUNDS": 25000.0,    # -5.0% exact drift
        "MCX_GOLD": 15000.0,
        "GOVT_10Y_GSEC": 15000.0,
    }
    plan_exact = calculate_portfolio_drift(holdings_exact, targets, threshold_pct=5.0)
    assert plan_exact.max_drift_pct == 5.0
    assert plan_exact.rebalance_recommended is True


def test_action_types_trade_directions_and_hold_threshold():
    """Verify overweight -> SELL, underweight -> BUY, and |trade| <= 1.0 -> HOLD."""
    holdings = {
        "NIFTY_EQUITIES": 70000.0,
        "GOVT_10Y_GSEC": 30000.0,
        "MCX_GOLD": 0.0,
    }
    targets = {
        "NIFTY_EQUITIES": 50.0,   # Percentage scale (> 1.5) normalized automatically
        "GOVT_10Y_GSEC": 50.0,
        "MCX_GOLD": 0.0,
    }

    plan = calculate_portfolio_drift(holdings, targets, threshold_pct=5.0)
    inst_map = {inst["asset_code"]: inst for inst in plan.instructions}

    assert inst_map["NIFTY_EQUITIES"].action == "SELL"
    assert inst_map["NIFTY_EQUITIES"].trade_amount == 20000.0
    assert inst_map["GOVT_10Y_GSEC"].action == "BUY"
    assert inst_map["GOVT_10Y_GSEC"].trade_amount == 20000.0
    assert inst_map["MCX_GOLD"].action == "HOLD"


def test_generate_rebalancing_orders_and_min_trade_filter():
    """Verify executable order output structure and min_trade_amount_inr filtering."""
    holdings = {
        "NIFTY_EQUITIES": 55000.0,
        "MUTUAL_FUNDS": 30050.0,  # Diff is 50 INR (< min_trade_amount_inr=100)
        "MCX_GOLD": 14950.0,
    }
    targets = {"NIFTY_EQUITIES": 0.40, "MUTUAL_FUNDS": 0.30, "MCX_GOLD": 0.30}

    report = generate_rebalancing_orders(
        current_holdings=holdings,
        target_weights=targets,
        drift_threshold_pct=5.0,
        min_trade_amount_inr=100.0,
    )
    assert report["rebalance_triggered"] is True
    assert report["status"] == "REBALANCE_REQUIRED"
    assert report["orders_count"] == 2
    assert all(o["amount_inr"] >= 100.0 for o in report["orders"])
    assert len(report["trade_instructions"]) == 2

    within_tol = generate_rebalancing_orders(
        {"A": 51.0, "B": 49.0}, {"A": 0.5, "B": 0.5}, drift_threshold_pct=5.0
    )
    assert within_tol["status"] == "PORTFOLIO_WITHIN_TOLERANCE"


def test_rebalancer_invalid_inputs_raise():
    with pytest.raises(ValueError, match="Sum of target weights"):
        calculate_portfolio_drift({"A": 100.0}, {"A": 0.0})

    with pytest.raises(ValueError, match="Total portfolio value"):
        calculate_portfolio_drift({"A": 0.0}, {"A": 1.0})
