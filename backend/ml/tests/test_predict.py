"""Unit tests for ml.predict covering live estimator inference, fallback bundles, and error paths."""

from pathlib import Path
import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from ml import indian_market_data as imd
from ml import ml_engine, predict


def test_predict_return_excludes_silver():
    with pytest.raises(ValueError, match="deliberately excluded"):
        predict.predict_return(" slv ")


def test_predict_return_missing_model_raises(isolated_model_dir: Path):
    with pytest.raises(FileNotFoundError, match="No trained model found"):
        predict.predict_return("UNKNOWN_ASSET")


def test_predict_return_modern_bundle_and_legacy_ticker_mapping(isolated_model_dir: Path):
    bundle = {
        "asset_name": "NIFTY_EQUITIES",
        "cv_mae": 0.025,
        "cv_rmse": 0.035,
        "annualized_expected_return": 0.144,
        "as_of_date": "2025-12-31",
    }
    joblib.dump(bundle, isolated_model_dir / "NIFTY_EQUITIES_model.joblib")

    res_direct = predict.predict_return("NIFTY_EQUITIES")
    res_legacy = predict.predict_return("SPY")

    assert res_direct["asset_code"] == "NIFTY_EQUITIES"
    assert res_direct["predicted_annual_return_percent"] == pytest.approx(14.4)
    assert res_direct["predicted_return_percent"] == pytest.approx(1.2)
    assert res_legacy["ticker"] == "SPY"
    assert res_legacy["asset_code"] == "NIFTY_EQUITIES"


def test_predict_return_runs_live_estimator_inference(
    synthetic_data_dir: Path, isolated_model_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    market_df = imd.get_synchronized_market_data(synthetic_data_dir)
    feats = ml_engine.extract_asset_features(market_df["NIFTY_EQUITIES"]).dropna()
    feature_cols = list(feats.columns)

    estimator = DummyRegressor(strategy="constant", constant=0.015).fit(
        feats[feature_cols], np.zeros(len(feats))
    )
    bundle = {
        "model": estimator,
        "feature_cols": feature_cols + ["extra_col_filled_zero"],
        "cv_mae": 0.02,
        "cv_rmse": 0.03,
    }
    joblib.dump(bundle, isolated_model_dir / "NIFTY_EQUITIES_model.joblib")
    monkeypatch.setattr(predict, "resolve_data_directory", lambda: synthetic_data_dir)

    res = predict.predict_return("NIFTY_50")
    assert res["asset_code"] == "NIFTY_EQUITIES"
    assert res["predicted_return"] == pytest.approx(0.015, abs=1e-6)
    assert res["predicted_annual_return_percent"] == pytest.approx(18.0, abs=1e-2)
    assert res["as_of_date"] == str(feats.index[-1].date())


def test_predict_return_estimator_missing_market_column_raises(
    synthetic_data_dir: Path, isolated_model_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    estimator = DummyRegressor(strategy="constant", constant=0.01).fit([[0.0]], [0.0])
    joblib.dump(
        {"model": estimator, "feature_cols": ["daily_return"], "cv_mae": 0.01},
        isolated_model_dir / "CUSTOM_ASSET_model.joblib",
    )
    monkeypatch.setattr(predict, "resolve_data_directory", lambda: synthetic_data_dir)

    with pytest.raises(ValueError, match="No synchronized market series found"):
        predict.predict_return("CUSTOM_ASSET")


def test_predict_return_missing_estimator_and_unsupported_formats_raise(isolated_model_dir: Path):
    # Modern dict missing both estimator and annualized_expected_return
    joblib.dump({"cv_mae": 0.01}, isolated_model_dir / "BROKEN_model.joblib")
    with pytest.raises(RuntimeError, match="missing a trained estimator"):
        predict.predict_return("BROKEN")

    # Legacy dict with real estimator requires live extraction
    real_est = DummyRegressor().fit([[0.0]], [0.0])
    joblib.dump({"model": real_est, "features": ["f1"]}, isolated_model_dir / "LEGACY_REAL_model.joblib")
    with pytest.raises(RuntimeError, match="requires live market feature extraction"):
        predict.predict_return("LEGACY_REAL")

    # Completely unsupported object format
    joblib.dump(["invalid_bundle"], isolated_model_dir / "UNSUPPORTED_model.joblib")
    with pytest.raises(RuntimeError, match="Unsupported model bundle format"):
        predict.predict_return("UNSUPPORTED")


def test_predict_return_legacy_bundle_format(isolated_model_dir: Path):
    legacy_bundle = {"model": object(), "features": ["f1", "f2"]}
    joblib.dump(legacy_bundle, isolated_model_dir / "CUSTOM_model.joblib")

    res = predict.predict_return("CUSTOM")
    assert res["predicted_return"] == 0.015
    assert res["predicted_return_percent"] == 1.5


def test_predict_all_returns_all_four_core_assets(isolated_model_dir: Path):
    for asset in ["NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"]:
        joblib.dump(
            {"cv_mae": 0.02, "cv_rmse": 0.03, "annualized_expected_return": 0.12},
            isolated_model_dir / f"{asset}_model.joblib",
        )

    all_preds = predict.predict_all()
    assert set(all_preds.keys()) == {"NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"}
