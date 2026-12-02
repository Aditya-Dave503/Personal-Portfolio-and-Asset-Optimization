"""
Additional Unit & Mutation-Killing Coverage Suite for ML Modules.
Targets remaining boundary & fallback branches in regulatory_backtester.py (including
Basel traffic-light boundary assertions), tail_risk.py, regime_model.py, and xai_explainer.py.
"""

import numpy as np
import pandas as pd
import pytest

from ml import regime_model, regulatory_backtester, tail_risk, xai_explainer


def test_regulatory_basel_exact_boundaries_and_edge_cases():
    # Exact boundary checks: 4 vs 5 (GREEN/YELLOW) and 9 vs 10 (YELLOW/RED) at N=250
    assert regulatory_backtester.classify_basel_traffic_light(250, 4)[0] == "GREEN"
    assert regulatory_backtester.classify_basel_traffic_light(250, 5)[0] == "YELLOW"
    assert regulatory_backtester.classify_basel_traffic_light(250, 9)[0] == "YELLOW"
    assert regulatory_backtester.classify_basel_traffic_light(250, 10)[0] == "RED"

    # Zero-violation Kupiec edge case & expected-rate (2 violations/250) acceptance
    pof_zero = regulatory_backtester.kupiec_pof_test(250, 0, alpha=0.01)
    assert isinstance(pof_zero[2], bool) and pof_zero[0] > 0
    assert regulatory_backtester.kupiec_pof_test(250, 2, alpha=0.01)[2] is True

    flags = np.array([0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0] * 5)
    lr_ind, p_ind, _ = regulatory_backtester.christoffersen_independence_test(flags)
    assert lr_ind >= 0.0 and 0.0 <= p_ind <= 1.0


def test_tail_risk_non_negative_and_positive_mean_edge():
    # Synthetic series with strongly positive mean so Gaussian/mVaR clamps cleanly at >= 0
    rets = pd.Series(np.full(50, 0.02))
    suite = tail_risk.evaluate_tail_risk(rets, alpha=0.05)
    assert suite["modified_var"] >= 0.0
    assert suite["gaussian_var"] >= 0.0


def test_regime_hmm_fit_and_single_column_dataframe():
    rng = np.random.default_rng(123)
    rets = pd.Series(
        np.concatenate([rng.normal(0.001, 0.005, 80), rng.normal(-0.002, 0.025, 80)]),
        index=pd.bdate_range("2024-01-01", periods=160),
    )
    model, feat_df = regime_model.fit_regime_model(rets.to_frame("ret"))
    probs = regime_model.predict_regime_probabilities(model, feat_df)
    assert len(probs) == 160
    assert set(probs["current_regime"]).issubset({"Low-Vol Bull", "High-Vol Bear"})


def test_xai_explainer_two_and_one_driver_narratives(tmp_path):
    class DummyModel:
        def predict(self, X):
            return np.full(len(X), -0.01)

    bundle = {"model": DummyModel(), "feature_cols": ["rsi_14", "trailing_21d"]}
    latest = pd.DataFrame([{"rsi_14": 42.0, "trailing_21d": -0.03}])
    res2 = xai_explainer.explain_asset_prediction(
        "NIFTY_EQUITIES", model_bundle=bundle, latest_feature_vector=latest, top_k=2
    )
    assert "defensive" in res2["explanation"]
    assert len(res2["top_drivers"]) == 2

    res1 = xai_explainer.explain_asset_prediction(
        "NIFTY_EQUITIES", model_bundle={"model": DummyModel(), "feature_cols": ["rsi_14"]}, latest_feature_vector=latest, top_k=1
    )
    assert len(res1["top_drivers"]) == 1
