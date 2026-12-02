import numpy as np
import pandas as pd
import pytest

from ml.indian_market_data import get_synchronized_market_data, resolve_data_directory
from ml.ml_engine import extract_asset_features, train_and_forecast_all
from ml.pipeline import run_pipeline
from ml.predict import predict_all, predict_return


def test_predict_return_uses_real_trained_models_not_hardcoded_12_pct():
    preds = predict_all()
    assert set(preds.keys()) == {"NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"}

    annual_returns = [preds[a]["predicted_annual_return_percent"] for a in preds]
    # Real ML models produce distinct per-asset predictions (not identical 12.0%)
    assert len(set(annual_returns)) > 1
    assert any(r != 12.0 for r in annual_returns)

    # Legacy alias maps cleanly and matches direct asset prediction
    assert predict_return("SPY")["predicted_return"] == preds["NIFTY_EQUITIES"]["predicted_return"]


def test_ml_model_responds_to_different_input_features():
    import joblib
    from ml.ml_engine import MODEL_DIR

    bundle = joblib.load(MODEL_DIR / "NIFTY_EQUITIES_model.joblib")
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]

    data_dir = resolve_data_directory()
    market_df = get_synchronized_market_data(data_dir)
    features = extract_asset_features(market_df["NIFTY_EQUITIES"]).dropna()

    sample_rows = features[feature_cols].iloc[[0, len(features) // 2, -1]]
    preds = model.predict(sample_rows)
    assert len(set(np.round(preds, 6))) > 1


def test_pipeline_outputs_vary_with_risk_profile_and_mode_and_are_reproducible():
    low_risk = run_pipeline(
        investment_amount=100000,
        explicit_risk_score=2,
        optimization_mode="min_variance",
        max_loss_tolerance_pct=0.10,
    )
    high_risk = run_pipeline(
        investment_amount=100000,
        explicit_risk_score=9,
        optimization_mode="max_sharpe",
        max_loss_tolerance_pct=0.30,
    )
    repeated = run_pipeline(
        investment_amount=100000,
        explicit_risk_score=9,
        optimization_mode="max_sharpe",
        max_loss_tolerance_pct=0.30,
    )

    low_weights = {a["asset_code"]: a["weight_percent"] for a in low_risk["allocations"]}
    high_weights = {a["asset_code"]: a["weight_percent"] for a in high_risk["allocations"]}
    rep_weights = {a["asset_code"]: a["weight_percent"] for a in repeated["allocations"]}

    # Distinct risk profiles & modes allocate differently (G-Sec higher in conservative min_variance)
    assert low_weights["GOVT_10Y_GSEC"] > high_weights["GOVT_10Y_GSEC"]
    assert high_weights["NIFTY_EQUITIES"] > low_weights["NIFTY_EQUITIES"]
    assert low_risk["expected_annual_volatility_pct"] < high_risk["expected_annual_volatility_pct"]

    # Identical inputs are reproducible
    assert high_weights == rep_weights
    assert high_risk["expected_annual_return_pct"] == repeated["expected_annual_return_pct"]
    assert high_risk["sharpe_ratio"] == repeated["sharpe_ratio"]


def test_investment_amount_scales_rupees_while_preserving_percentage_weights():
    p1 = run_pipeline(
        investment_amount=100000,
        explicit_risk_score=6,
        optimization_mode="black_litterman",
        max_loss_tolerance_pct=0.10,
    )
    p2 = run_pipeline(
        investment_amount=200000,
        explicit_risk_score=6,
        optimization_mode="black_litterman",
        max_loss_tolerance_pct=0.10,
    )

    assert p1["expected_annual_return_pct"] == p2["expected_annual_return_pct"]
    a1 = {a["asset_code"]: a for a in p1["allocations"]}
    a2 = {a["asset_code"]: a for a in p2["allocations"]}
    for code in a1:
        assert a1[code]["weight_percent"] == a2[code]["weight_percent"]
        assert abs(a2[code]["allocated_amount"] - (2 * a1[code]["allocated_amount"])) <= 0.05
