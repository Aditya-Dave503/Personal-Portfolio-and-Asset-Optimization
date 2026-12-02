# ML Pipeline Test Suite — Changelog

Summary of changes made over the previous `backend/ml/tests/` suite:

## 1. Consolidated Redundant Suites
- Removed 4 duplicate test files (`test_data_integrity.py`, `test_feature_causality.py`, `test_optimizer_engine.py`, `test_ml_models.py`) whose checks already existed in `test_ml_pipeline.py`, `test_ml_unit_and_causality.py`, `test_ml_models_and_profiler.py`, and `test_optimizers_and_nfr.py`.
- Isolated model-training tests in `test_ml_models_and_profiler.py` via `isolated_model_dir` so test runs never overwrite `saved_models/*.joblib`.

## 2. Added New Test Coverage & Suites
- **`test_defect_clusters_coverage.py`**: Added unit and integration coverage for `goal_optimizer.py` (Differential Evolution refinement, simplex projection, hybrid search, infeasible fallback), `optimizer.py`, `train_model.py`, `data_loader.py`, and `tracking.py`.
- **`test_adversarial_and_boundaries.py`**: Added boundary value and error-handling tests for risk-score endpoints (`1`, `10`, `0`, `11`), loss tolerance bounds `(0, 1]`, INR rounding residuals, zero-variance HRP assets, corrupted `.joblib` files, short return series, malformed CSVs, and Kupiec/Basel edge cases.
- **`test_property_and_mutation.py`**: Added randomized property-based tests for HRP, rebalancer, tail risk, and portfolio optimization alongside mutation-sensitivity checks.
- **`test_static_and_hygiene.py`**: Added static AST checks for syntax validity, bare `except:` blocks, mutable default arguments, debugger leftovers, and module docstrings.
- **`test_use_case_acceptance.py` & `TEST_PLAN.md`**: Added end-to-end use-case scenario tests (basic, alternate, and error flows), backend `portfolio_service` contract checks, and a use-case traceability matrix.

## 3. Expanded Existing Module Suites & Fixes
- Expanded tests in `test_predict.py` (live estimator inference and bundle errors), `test_rebalancer.py` (order generation and exact threshold equality), `test_inflation_calculator.py` (SIP and portfolio inflation helpers), `test_regime_hmm.py` (fitting, probability mapping, diagnostics), `test_crisis_simulator.py` (mocked `yfinance` parsing and error cases), and `test_ml_engine.py` (`calculate_spearman_ic`).
- Added `pytest.ini` to filter `statsmodels` date-index `ValueWarning` noise while keeping real warnings visible.
- Fixed edge-case bugs uncovered during testing in `hrp_optimizer.py` (zero-variance covariance division and weight-rounding residual), `rebalancer.py` (floating-point equality at `max_drift == threshold_pct`), `goal_optimizer.py` (`min_funds` sampling bound), `ml_engine.py` (minimum aligned samples guard), and `indian_market_data.py` (readability check in `resolve_data_directory`).

## Verification
- **Command:** `python -m pytest tests --cov=. --cov-report=term-missing -q` (from `backend/ml/`)
- **Result:** `200 passed, 1 warning` with **87%** overall coverage (up from **78%**).
