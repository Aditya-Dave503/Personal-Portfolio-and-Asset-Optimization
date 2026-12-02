# ML Pipeline Test Plan & Use-Case Traceability Matrix

Key testing layers covered across `backend/ml/tests/`:
- **High-Complexity Module Coverage**: Focused coverage on `goal_optimizer.py`, `portfolio_optimizer.py`, `ml_engine.py`, `predict.py`, `regime_model.py`, and `rebalancer.py`.
- **Adversarial & Boundary Partitioning**: Invalid, degenerate, and boundary value tests in `test_adversarial_and_boundaries.py`.
- **Property-Based & Mutation Checks**: Randomized fuzz tests and fault-injection checks in `test_property_and_mutation.py`.
- **Static + Dynamic Testing**: Pre-execution AST & hygiene checks in `test_static_and_hygiene.py`.
- **Redundancy Elimination**: Consolidated duplicate wrapper tests into single canonical test locations.

---

## Use-Case Scenario -> Test Case Traceability Matrix

| Use Case | Scenario ID | Flow Type | Execution Preconditions & Data | Mapped Test Module / Function | Expected Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UC-1: Risk Profiling** | UC1-S1 | Basic Flow | Valid demographics (`age=23..68`, `horizon=3..25`, `loss=0.06..0.40`) | `test_risk_profiler.py` / `test_ml_models_and_profiler.py` | Continuous `R_u in [0.05, 0.95]`, discrete score `1..10`, monotonic lifecycle ordering |
| **UC-1: Risk Profiling** | UC1-S2 | Alternate Flow | `max_loss_amount` in INR or fraction (`<= 1.0`) with `target_amount` | `test_risk_profiler.py::test_calculate_user_risk_profile_handles_invalid_demographics_and_loss_amount` | Accurate conversion to `max_loss_tolerance_pct` |
| **UC-1: Risk Profiling** | UC1-S3 | Error/Boundary Flow | Extreme age (`17`, `101`), `horizon=0`, negative savings ratio | `test_adversarial_and_boundaries.py::test_risk_profiler_extreme_nan_and_string_like_boundaries` | Safe fallback to clamped bounds without crash |
| **UC-2: Market Data & Features** | UC2-S1 | Basic Flow | 4-asset Indian CSVs (`NIFTY_EQUITIES`, `MUTUAL_FUNDS`, `MCX_GOLD`, `GOVT_10Y_GSEC`) | `test_indian_market_data.py`, `test_ml_unit_and_causality.py` | Zero NaNs, chronological index, Silver strictly excluded, duration-convexity G-Sec returns |
| **UC-2: Market Data & Features** | UC2-S2 | Alternate Flow | Custom `--data-dir` or unreadable parent folder | `test_indian_market_data.py::test_resolve_data_directory_custom_valid` | Resolves readable directory cleanly |
| **UC-2: Market Data & Features** | UC2-S3 | Error Flow | Missing CSV, missing columns, all-negative/invalid-date rows, `<252` rows | `test_defect_clusters_coverage.py`, `test_adversarial_and_boundaries.py` | Raises `FileNotFoundError` / `ValueError` or cleans empty rows without lookahead |
| **UC-3: ML Forecasting & Inference** | UC3-S1 | Basic Flow | Synchronized returns -> Walk-Forward CV -> `saved_models/*.joblib` | `test_ml_engine.py`, `test_predict.py` | Clamped annual return `[-25%, +35%]`, positive `residual_variance_21d`, live estimator inference |
| **UC-3: ML Forecasting & Inference** | UC3-S2 | Alternate Flow | Legacy ticker aliases (`SPY`, `TLT`, `GLD`, `nifty_50`) | `test_predict.py`, `test_ml_models_and_profiler.py` | Maps cleanly to corresponding Indian asset code |
| **UC-3: ML Forecasting & Inference** | UC3-S3 | Error Flow | Silver `"SLV"`, missing `.joblib`, corrupted `.joblib`, missing estimator | `test_predict.py`, `test_adversarial_and_boundaries.py` | Explicit `ValueError` (`SLV`), `FileNotFoundError`, or `RuntimeError` |
| **UC-4: Portfolio Optimization** | UC4-S1 | Basic Flow | Valid capital (`>0`), `risk_score in [1, 10]`, modes (`black_litterman`, `max_sharpe`, `min_variance`) | `test_use_case_acceptance.py::test_uc4_basic_flow_and_api_service_contract_across_modes` | `sum(weight_percent) == 100`, exact INR residual match, satisfies `portfolio_service` contract |
| **UC-4: Portfolio Optimization** | UC4-S2 | Alternate Flow | Ultra-strict `max_loss_tolerance_pct=0.001` | `test_use_case_acceptance.py::test_uc4_alternate_flow_strict_var_triggers_violation_status` | Nonlinear VaR fallback executes and flags `VIOLATED (Needs More G-Sec)` |
| **UC-4: Portfolio Optimization** | UC4-S3 | Error/Boundary Flow | `amount <= 0`, `risk_score in {0, 11}`, `max_loss_tolerance_pct in {0.0, 1.5}`, `amount=100000.33` | `test_adversarial_and_boundaries.py` | Raises `ValueError` on invalid inputs; exact `100%` and exact INR sum on `1` / `10` boundaries |
| **UC-5: Goal Simulation & DE Search** | UC5-S1 | Basic + Hybrid Flow | Stock/MF monthly return panel + target wealth + SIP | `test_goal_simulator.py`, `test_defect_clusters_coverage.py` | Vectorized MBB + Differential Evolution respects box/fund bounds |
| **UC-5: Goal Simulation & DE Search** | UC5-S2 | Alternate/Error Flow | Impossible target (`1e9`), `capital=0`, negative capital/vol/horizon | `test_defect_clusters_coverage.py`, `test_adversarial_and_boundaries.py` | Falls back to minimum constraint excess or raises `ValueError` |
| **UC-6: Monitoring, Risk & Compliance** | UC6-S1 | Basic + Alternate + Error | Drift (`<5%` vs `==5%` vs `>5%`), 2008/2020 crises, HMM regimes, Basel-III VaR, Fisher inflation | `test_rebalancer.py`, `test_crisis_simulator.py`, `test_regime_hmm.py`, `test_regulatory_var.py`, `test_inflation_calculator.py`, `test_use_case_acceptance.py` | Self-financing orders (`net_impact <= 1.0`), Green/Yellow/Red zones, monotonic real wealth |
