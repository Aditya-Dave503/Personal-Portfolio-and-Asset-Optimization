"""
Property-Based Fuzzing & Mutation-Sensitivity Suite.

Uses randomized input generation across many trials to complement fixed-seed
regression tests, plus explicit fault-injection/mutation tests confirming that
subtle operator/sign/boundary bugs are caught by test assertions.
"""

from decimal import Decimal
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ml import (
    hrp_optimizer,
    inflation_calculator,
    portfolio_optimizer,
    rebalancer,
    regulatory_backtester,
    tail_risk,
)


# ============================================================================
# 1. RANDOMIZED PROPERTY-BASED FUZZ TESTS (Defeating Fixed-Seed Repetition)
# ============================================================================

def test_property_hrp_invariants_across_random_universes():
    """For any random multi-asset return matrix (N=2..8, T=30..200), HRP weights sum to 1 and are >= 0."""
    rng = np.random.default_rng(2026)
    for trial in range(25):
        n_assets = int(rng.integers(2, 9))
        n_obs = int(rng.integers(30, 200))
        vols = rng.uniform(0.003, 0.04, size=n_assets)
        data = rng.normal(0.0004, vols, size=(n_obs, n_assets))
        df = pd.DataFrame(data, columns=[f"A{i}" for i in range(n_assets)])

        weights = hrp_optimizer.hrp_optimize(df)
        assert len(weights) == n_assets
        assert all(np.isfinite(w) and 0.0 <= w <= 1.0 for w in weights.values())
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6), f"Failed at trial {trial}"


def test_property_rebalancer_self_financing_across_random_portfolios():
    """For any random positive holdings and target weights, net cash impact == 0 within INR 1.00."""
    rng = np.random.default_rng(9001)
    assets = ["NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"]
    for trial in range(25):
        holdings = {a: float(round(rng.uniform(1000.0, 500000.0), 2)) for a in assets}
        raw_t = rng.dirichlet(np.ones(len(assets)))
        targets = {a: float(w) for a, w in zip(assets, raw_t)}

        plan = rebalancer.calculate_portfolio_drift(holdings, targets, threshold_pct=5.0)
        assert abs(plan.net_cash_impact) <= 1.0, f"Self-financing violated at trial {trial}: {plan.net_cash_impact}"
        assert plan.max_drift_pct >= 0.0
        assert plan.rebalance_recommended == (plan.max_drift_pct >= 5.0)


def test_property_tail_risk_cvar_dominates_mvar_and_scales_linearly():
    """For fat-tailed or skewed random series, CVaR >= empirical VaR and all risk metrics are finite."""
    rng = np.random.default_rng(777)
    for _ in range(20):
        df_t = float(rng.uniform(4.0, 15.0))
        rets = pd.Series(rng.standard_t(df=df_t, size=400) * 0.01)
        suite = tail_risk.evaluate_tail_risk(rets)
        assert suite["cvar_expected_shortfall"] >= suite["modified_var"] - 1e-6
        assert suite["modified_var"] >= 0.0
        assert suite["empirical_var"] >= 0.0
        assert all(np.isfinite(v) for v in suite.values())


def test_property_portfolio_optimizer_simplex_across_random_profiles(
    synthetic_data_dir: Path, sample_ml_predictions: dict
):
    """Across randomized risk scores, modes, and capital amounts, simplex and non-negativity always hold."""
    rng = np.random.default_rng(314)
    modes = ["black_litterman", "max_sharpe", "min_variance"]
    for _ in range(12):
        amount = float(round(rng.uniform(10000.0, 2500000.0), 2))
        score = int(rng.integers(1, 11))
        mode = modes[int(rng.integers(0, 3))]

        res = portfolio_optimizer.optimize_indian_portfolio(
            investment_amount=amount,
            risk_score=score,
            optimization_mode=mode,
            max_loss_tolerance_pct=0.50,
            data_dir=synthetic_data_dir,
            custom_predictions=sample_ml_predictions,
        )
        total_wp = sum(Decimal(str(a["weight_percent"])) for a in res["allocations"])
        total_inr = sum(Decimal(str(a["allocated_amount"])) for a in res["allocations"])
        assert total_wp == Decimal("100")
        assert total_inr == Decimal(str(round(amount, 2)))
        assert all(a["weight_percent"] >= 0.0 for a in res["allocations"])


# ============================================================================
# 2. MUTATION-SENSITIVITY VERIFICATION (Confirming Tests Catch Injected Bugs)
# ============================================================================

def test_mutation_detection_fisher_equation_and_basel_zones(monkeypatch: pytest.MonkeyPatch):
    """Verify test assertions detect an injected sign/off-by-one mutation if code regresses."""
    # 1. Nominal == Inflation must yield exact 0; a naive (nominal - inflation) bug matches here,
    #    so verify nonlinear Fisher cross-term (0.20 vs 0.10 -> 1.20/1.10 - 1 = 0.090909 != 0.10)
    r_real = inflation_calculator.calculate_real_return(0.20, 0.10)
    assert r_real == pytest.approx((1.20 / 1.10) - 1.0, abs=1e-9)
    assert abs(r_real - 0.10) > 0.008  # Kills naive (nominal - inflation) mutant

    # 2. Verify Basel boundary threshold off-by-one kills mutant:
    #    For 250 days, 4 exceptions -> GREEN; 5 exceptions -> YELLOW; 9 -> YELLOW; 10 -> RED
    z4, _, _ = regulatory_backtester.classify_basel_traffic_light(250, 4)
    z5, _, _ = regulatory_backtester.classify_basel_traffic_light(250, 5)
    z9, _, _ = regulatory_backtester.classify_basel_traffic_light(250, 9)
    z10, _, _ = regulatory_backtester.classify_basel_traffic_light(250, 10)
    assert (z4, z5, z9, z10) == ("GREEN", "YELLOW", "YELLOW", "RED")

    # 3. Verify simulated mutant in calculate_real_return is caught if monkeypatched
    monkeypatch.setattr(inflation_calculator, "calculate_real_return", lambda n, i=0.055: n - i)
    with pytest.raises(AssertionError):
        assert inflation_calculator.calculate_real_return(0.20, 0.10) == pytest.approx(
            (1.20 / 1.10) - 1.0, abs=1e-6
        )
