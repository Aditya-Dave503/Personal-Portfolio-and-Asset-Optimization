"""
Inflation-Adjusted Purchasing Power & Real Return Tests
Verifies Fisher equation calculations, SIP compounding, portfolio adjustments, and validation bounds.
"""
import pytest
from ml.inflation_calculator import (
    adjust_portfolio_for_inflation,
    calculate_real_return,
    compute_inflation_adjusted_wealth,
    convert_asset_returns_to_real,
)


def test_fisher_equation_nominal_equals_inflation():
    """If nominal return equals inflation rate, real return must be exactly 0.0%."""
    r_real = calculate_real_return(nominal_return=0.06, inflation_rate=0.06)
    assert abs(r_real) < 1e-6


def test_zero_inflation_real_equals_nominal():
    """When inflation is 0%, real return equals nominal return."""
    r_real = calculate_real_return(nominal_return=0.12, inflation_rate=0.0)
    assert r_real == pytest.approx(0.12)


def test_negative_real_return_purchasing_power_erosion():
    """When inflation exceeds return (e.g. savings account 3% vs inflation 6%), real return is negative."""
    r_real = calculate_real_return(nominal_return=0.03, inflation_rate=0.06)
    assert r_real < 0.0


def test_inflation_adjusted_wealth_projection_and_sip():
    """Verify purchasing power discounting for lump-sum and monthly SIP investments."""
    res = compute_inflation_adjusted_wealth(
        starting_capital=100000.0,
        annual_nominal_return=0.10,
        horizon_years=10,
        annual_inflation_rate=0.05,
    )
    assert res.nominal_future_wealth > res.starting_capital
    assert res.real_purchasing_power_today < res.nominal_future_wealth
    assert res.real_purchasing_power_today > res.starting_capital
    assert res.inflation_drag_rupees > 0
    assert res.purchasing_power_loss_pct > 0

    # Monthly SIP with positive rate vs zero nominal rate branch
    sip_pos = compute_inflation_adjusted_wealth(
        starting_capital=0.0,
        annual_nominal_return=0.12,
        horizon_years=5,
        annual_inflation_rate=0.05,
        monthly_sip=10000.0,
    )
    assert sip_pos.nominal_future_wealth > 600000.0
    assert sip_pos.real_purchasing_power_today < sip_pos.nominal_future_wealth

    sip_zero_ret = compute_inflation_adjusted_wealth(
        starting_capital=0.0,
        annual_nominal_return=0.0,
        horizon_years=2,
        annual_inflation_rate=0.05,
        monthly_sip=5000.0,
    )
    assert sip_zero_ret.nominal_future_wealth == pytest.approx(5000.0 * 24, abs=1e-2)


def test_adjust_portfolio_and_convert_asset_returns_to_real(sample_ml_predictions: dict):
    summary = adjust_portfolio_for_inflation(
        nominal_expected_return=0.12,
        current_wealth=500000.0,
        horizon_years=10,
        cpi_inflation_rate=0.06,
    )
    assert summary["exact_real_annual_return_pct"] == pytest.approx(((1.12 / 1.06) - 1.0) * 100.0, abs=0.05)
    assert summary["wealth_multiplier_nominal"] > summary["wealth_multiplier_real"] > 1.0
    assert summary["purchasing_power_retention_pct"] < 100.0

    preds = dict(sample_ml_predictions)
    preds["LOW_CASH"] = {"annualized_expected_return": 0.03}
    real_map = convert_asset_returns_to_real(preds, cpi_inflation_rate=0.055)
    assert real_map["NIFTY_EQUITIES"]["is_wealth_generating"] is True
    assert real_map["LOW_CASH"]["is_wealth_generating"] is False
    assert real_map["LOW_CASH"]["real_annual_return_pct"] < 0.0


def test_inflation_calculator_invalid_inputs_raise():
    with pytest.raises(ValueError, match="Inflation rate cannot be <= -100%"):
        calculate_real_return(0.10, inflation_rate=-1.0)

    with pytest.raises(ValueError, match="Starting capital must be non-negative"):
        compute_inflation_adjusted_wealth(-100.0, 0.10, 5)

    with pytest.raises(ValueError, match="Horizon years must be strictly positive"):
        compute_inflation_adjusted_wealth(1000.0, 0.10, 0)
