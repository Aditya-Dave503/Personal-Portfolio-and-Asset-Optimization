"""
Macroeconomic Regime-Switching Model Tests (Gaussian HMM)
Verifies Markov transition matrix stochastic properties, state ordering, fitting APIs, and risk scaling.
"""
import pytest
import numpy as np
import pandas as pd

from ml.regime_model import (
    GaussianHMM2State,
    detect_market_regimes,
    fit_regime_model,
    get_current_macro_regime,
    predict_regime_probabilities,
)


def test_hmm_transition_matrix_stochastic_property():
    """Transition matrix rows must strictly sum to 1.0 (Markov transition property)."""
    rng = np.random.default_rng(42)
    calm = rng.normal(0.0008, 0.007, 100)
    turbulent = rng.normal(-0.002, 0.025, 100)
    returns = np.concatenate([calm, turbulent])

    hmm = GaussianHMM2State(max_iter=30)
    hmm.fit(returns)

    row_sums = np.sum(hmm.A, axis=1)
    np.testing.assert_allclose(row_sums, [1.0, 1.0], atol=1e-4)
    assert (hmm.A >= 0.0).all() and (hmm.A <= 1.0).all()


def test_hmm_volatility_state_ordering():
    """State 0 must strictly represent the lower-volatility calm regime."""
    rng = np.random.default_rng(101)
    calm = rng.normal(0.001, 0.006, 150)
    panic = rng.normal(-0.001, 0.022, 150)
    returns = np.concatenate([calm, panic])

    hmm = GaussianHMM2State(max_iter=30)
    hmm.fit(returns)

    assert hmm.stds[0] < hmm.stds[1], (
        f"State 0 volatility ({hmm.stds[0]:.4f}) must be less than State 1 ({hmm.stds[1]:.4f})"
    )


def test_hmm_insufficient_observations_raises():
    """GaussianHMM2State.fit must reject series shorter than 50 observations."""
    hmm = GaussianHMM2State()
    with pytest.raises(ValueError, match="At least 50 observations"):
        hmm.fit(np.zeros(49))


def test_filtered_probabilities_bounds():
    """Filtered probabilities P(S_t | x_1...x_t) must be bounded in [0, 1] and sum to 1."""
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0005, 0.012, 100)

    hmm = GaussianHMM2State(max_iter=20)
    hmm.fit(returns)
    probs = hmm.predict_filtered_probabilities(returns)

    assert probs.shape == (100, 2)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(100), atol=1e-5)


def test_detect_market_regimes_and_diagnostic_pipeline():
    """End-to-end regime output formatting, risk aversion scaling, and macro diagnostic."""
    dates = pd.date_range("2025-01-01", periods=120, freq="B")
    rng = np.random.default_rng(99)
    s = pd.Series(rng.normal(0.0004, 0.01, 120), index=dates)

    out = detect_market_regimes(s, base_risk_aversion=5.0)
    assert len(out.states) == 2
    assert 0.0 <= out.panic_probability <= 1.0
    assert out.effective_risk_aversion >= 5.0
    assert out.active_regime_id in [0, 1]
    assert len(out.historical_regimes) == 120

    diag = get_current_macro_regime(s)
    assert diag["active_regime"] in ("Low-Vol Bull", "High-Vol Bear")
    assert diag["low_vol_bull_probability_pct"] + diag["high_vol_bear_probability_pct"] == pytest.approx(100.0, abs=0.05)
    assert diag["recommended_action"] in ("Aggressive / Max Sharpe", "Defensive / Flight-to-Safety")


def test_fit_regime_model_and_predict_regime_probabilities():
    """Verify Series/ndarray input handling and posterior probability DataFrame output."""
    rng = np.random.default_rng(7)
    arr = rng.normal(0.0003, 0.011, 80)

    model, feat_df = fit_regime_model(arr)
    assert {"return", "volatility"}.issubset(feat_df.columns)
    assert len(feat_df) == 80

    probs_df = predict_regime_probabilities(model, feat_df)
    assert list(probs_df.columns) == ["low_vol_bull_prob", "high_vol_bear_prob", "current_regime"]
    np.testing.assert_allclose(
        probs_df["low_vol_bull_prob"] + probs_df["high_vol_bear_prob"],
        np.ones(80),
        atol=1e-5,
    )

    # Fallback uniform probability branch when model lacks predict_filtered_probabilities
    fallback_df = predict_regime_probabilities(object(), feat_df)
    assert (fallback_df["low_vol_bull_prob"] == 0.5).all()
