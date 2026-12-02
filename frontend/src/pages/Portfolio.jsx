import { useEffect, useState, useMemo } from "react";
import { Link, useSearchParams } from "react-router-dom";
import Notice from "../components/Notice.jsx";
import { analyticsApi, portfoliosApi, riskApi } from "../services/api.js";
import { useAuth } from "../context/AuthContext.jsx";

const OPTIMIZATION_MODES = [
  {
    value: "black_litterman",
    label: "Black-Litterman Model",
    badge: "Bayesian ML",
    desc: "Blends market equilibrium distributions with Machine Learning return forecasts.",
  },
  {
    value: "max_sharpe",
    label: "Maximum Sharpe Ratio",
    badge: "Risk-Adjusted",
    desc: "Optimizes risk-adjusted excess returns per unit of volatility.",
  },
  {
    value: "min_variance",
    label: "Minimum Volatility",
    badge: "Defensive",
    desc: "Minimizes portfolio return variance. Prioritizes stability and drawdown defense.",
  },
];

const ASSET_META = {
  NIFTY_EQUITIES: {
    name: "Nifty 50 Large-Cap Equities",
    category: "Equities",
    icon: "📈",
    color: "#28557d",
  },
  MUTUAL_FUNDS: {
    name: "Diversified Indian Mutual Funds",
    category: "Active Equities / Hybrid",
    icon: "💼",
    color: "#2d6b3c",
  },
  MCX_GOLD: {
    name: "Sovereign / MCX Gold",
    category: "Precious Metals",
    icon: "🪙",
    color: "#b58231",
  },
  GOVT_10Y_GSEC: {
    name: "10-Year Indian Government Securities",
    category: "Sovereign Debt",
    icon: "🏛️",
    color: "#5e3a75",
  },
};

function formatMoney(amount) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2,
  }).format(Number(amount || 0));
}

function formatPercent(val) {
  if (val === null || val === undefined || isNaN(val)) return "—";
  return `${Number(val).toFixed(2)}%`;
}

function formatDateTime(isoStr) {
  if (!isoStr) return "";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

export default function Portfolio() {
  const { token } = useAuth();
  const [searchParams] = useSearchParams();

  const initialAmount = searchParams.get("amount") || "250000";
  const goalName = searchParams.get("goalName") || "";
  const goalHorizon = searchParams.get("horizon") || "";

  const [investmentAmount, setInvestmentAmount] = useState(initialAmount);
  const [optimizationMode, setOptimizationMode] = useState("black_litterman");
  const [riskProfile, setRiskProfile] = useState(null);
  const [loadingProfile, setLoadingProfile] = useState(true);

  const [activePortfolio, setActivePortfolio] = useState(null);
  const [allocations, setAllocations] = useState([]);
  const [comparison, setComparison] = useState(null);
  const [insights, setInsights] = useState(null);
  const [rebalance, setRebalance] = useState(null);
  const [loadingInsights, setLoadingInsights] = useState(false);
  const [activeInsightTab, setActiveInsightTab] = useState("tail_inflation");
  const [cpiRate, setCpiRate] = useState("5.5");
  const [history, setHistory] = useState([]);

  const [optimizing, setOptimizing] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  useEffect(() => {
    let active = true;
    setLoadingProfile(true);

    riskApi
      .getMine(token)
      .then((profile) => {
        if (active) setRiskProfile(profile);
      })
      .catch((e) => {
        if (active && e.status !== 404) {
          setError(e.message);
        }
      })
      .finally(() => {
        if (active) setLoadingProfile(false);
      });

    loadHistory();

    return () => {
      active = false;
    };
  }, [token]);

  async function loadHistory(selectId = null) {
    setLoadingHistory(true);
    try {
      const data = await portfoliosApi.list(token);
      if (Array.isArray(data)) {
        setHistory(data);
        const targetId = selectId || (data.length > 0 ? data[0].id : null);
        if (targetId) {
          await loadPortfolioDetails(targetId);
        }
      }
    } catch (e) {
      setError(e.message);
    } finally {
      setLoadingHistory(false);
    }
  }

  async function loadPortfolioAnalytics(portfolioId, customCpi = cpiRate) {
    setLoadingInsights(true);
    try {
      const [ins, reb] = await Promise.all([
        analyticsApi.getPortfolioInsights(token, portfolioId, Number(customCpi || 5.5)).catch(() => null),
        analyticsApi.getPortfolioRebalance(token, portfolioId, 5.0).catch(() => null),
      ]);
      setInsights(ins);
      setRebalance(reb);
    } finally {
      setLoadingInsights(false);
    }
  }

  async function loadPortfolioDetails(portfolioId) {
    try {
      const [port, comp] = await Promise.all([
        portfoliosApi.get(token, portfolioId),
        portfoliosApi.compare(token, portfolioId).catch(() => null),
      ]);
      setActivePortfolio(port);
      setAllocations(Array.isArray(port?.allocations) ? port.allocations : []);
      setComparison(comp);
      loadPortfolioAnalytics(portfolioId);
    } catch (e) {
      setError(e.message);
    }
  }

  // Synchronized maximum loss amount and percentage for the current investment amount
  const effectiveLossBounds = useMemo(() => {
    const amountNum = Number(investmentAmount);
    if (!riskProfile || !amountNum || amountNum <= 0) {
      return null;
    }

    if (riskProfile.max_loss_percentage != null) {
      const pct = Number(riskProfile.max_loss_percentage);
      const effectiveAmount = Number(((amountNum * pct) / 100).toFixed(2));
      return {
        mode: "percentage",
        percentage: pct,
        amount: effectiveAmount,
        valid: pct > 0 && pct <= 100,
      };
    }

    const fixedAmount = Number(riskProfile.max_loss_amount || 0);
    const derivedPct = Number(((fixedAmount / amountNum) * 100).toFixed(2));
    return {
      mode: "amount",
      percentage: derivedPct,
      amount: fixedAmount,
      valid: fixedAmount > 0 && fixedAmount <= amountNum,
    };
  }, [investmentAmount, riskProfile]);

  async function handleOptimize(e) {
    e.preventDefault();
    setError("");
    setSuccess("");

    const amountNum = Number(investmentAmount);
    if (!amountNum || amountNum <= 0) {
      setError("Please specify a valid positive investment amount.");
      return;
    }

    if (!riskProfile) {
      setError("You must have a configured Risk Profile before running the portfolio optimizer.");
      return;
    }

    if (effectiveLossBounds && !effectiveLossBounds.valid) {
      setError(
        `Investment amount (${formatMoney(amountNum)}) cannot be less than your maximum loss limit (${formatMoney(effectiveLossBounds.amount)}). Increase the amount or update your risk profile.`
      );
      return;
    }

    setOptimizing(true);
    try {
      const result = await portfoliosApi.optimize(token, {
        investment_amount: amountNum,
        optimization_mode: optimizationMode,
      });

      setActivePortfolio(result);
      setAllocations(Array.isArray(result?.allocations) ? result.allocations : []);
      setSuccess("ML portfolio optimization generated and saved to your history.");

      if (result && result.id) {
        const comp = await portfoliosApi.compare(token, result.id).catch(() => null);
        setComparison(comp);
        await loadHistory(result.id);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setOptimizing(false);
    }
  }

  return (
    <div className="section-wrap inner-page portfolio-page">
      <div className="page-heading">
        <span className="eyebrow">ASSET ALLOCATION ENGINE</span>
        <h1>
          Portfolio <em>optimization.</em>
        </h1>
        <p>
          Allocate capital across Indian Equities, Mutual Funds, Gold, and Sovereign Debt using trained
          Machine Learning return forecasts and your calibrated risk boundaries.
        </p>
      </div>

      <Notice type="error" onClose={() => setError("")}>
        {error}
      </Notice>
      <Notice type="success" onClose={() => setSuccess("")}>
        {success}
      </Notice>

      {!loadingProfile && !riskProfile && (
        <div className="warning-banner-card">
          <span className="warning-icon">⚠️</span>
          <div>
            <strong>Risk Profile Required:</strong> You haven't set up your investment risk profile yet.
            The ML optimizer requires your horizon and loss tolerance to compute customized constraints.
            <div style={{ marginTop: "8px" }}>
              <Link to="/risk-profile" className="button button-small">
                Configure Risk Profile Now →
              </Link>
            </div>
          </div>
        </div>
      )}

      {goalName && (
        <div className="goal-target-banner">
          <span>🎯 Targeting Financial Goal:</span>
          <strong>{goalName}</strong>
          <small>
            ({formatMoney(investmentAmount)}
            {goalHorizon ? ` · ~${goalHorizon}-Yr Runway` : ""})
          </small>
        </div>
      )}

      <div className="portfolio-grid-layout">
        {/* Left Column: Optimization Launcher Form */}
        <div className="content-card portfolio-launcher-card">
          <span className="eyebrow">CONFIGURATION</span>
          <h2>Optimize Capital</h2>
          <p className="muted">
            Choose your investment sum and select the optimization methodology.
          </p>

          <form className="form-stack" onSubmit={handleOptimize}>
            <label>
              Investment Amount (₹)
              <div className="input-with-prefix">
                <span>₹</span>
                <input
                  type="number"
                  step="0.01"
                  min="1"
                  value={investmentAmount}
                  onChange={(e) => setInvestmentAmount(e.target.value)}
                  placeholder="e.g. 100000"
                  required
                />
              </div>
              {effectiveLossBounds && (
                <span className="label-help">
                  Effective Max Loss Budget: <strong>{formatMoney(effectiveLossBounds.amount)}</strong>{" "}
                  ({effectiveLossBounds.percentage.toFixed(2)}% of {formatMoney(investmentAmount)})
                </span>
              )}
            </label>

            <div className="field-block">
              <span className="field-block-label">Optimization Methodology</span>
              <div className="optimization-mode-picker" role="group" aria-label="Optimization Methodology">
                {OPTIMIZATION_MODES.map((mode) => (
                  <button
                    type="button"
                    key={mode.value}
                    aria-pressed={optimizationMode === mode.value}
                    className={`mode-option-card ${optimizationMode === mode.value ? "mode-option-active" : ""}`}
                    onClick={() => setOptimizationMode(mode.value)}
                  >
                    <div className="mode-option-header">
                      <strong>{mode.label}</strong>
                      <span className="mode-badge">{mode.badge}</span>
                    </div>
                    <p className="tiny-muted">{mode.desc}</p>
                  </button>
                ))}
              </div>
            </div>

            <button
              className="button button-full"
              type="submit"
              disabled={optimizing || !riskProfile}
            >
              {optimizing ? "Running ML Models…" : "Generate Optimal Portfolio"} <span>↗</span>
            </button>
          </form>

          {riskProfile && (
            <div className="active-risk-mini-card">
              <span className="eyebrow">BOUNDARIES APPLIED</span>
              <div className="mini-risk-stats">
                <div>
                  <small>Horizon:</small>
                  <strong>{riskProfile.investment_horizon_years} Yrs</strong>
                </div>
                <div>
                  <small>Loss Limit:</small>
                  <strong>
                    {effectiveLossBounds
                      ? `${formatMoney(effectiveLossBounds.amount)} (${effectiveLossBounds.percentage.toFixed(2)}%)`
                      : formatMoney(riskProfile.max_loss_amount)}
                  </strong>
                </div>
                <div>
                  <small>ML Risk Score:</small>
                  <strong>{riskProfile.calculated_risk_score || "Calibrated"}/10</strong>
                </div>
              </div>
            </div>
          )}

          {history.length > 0 && (
            <div className="active-risk-mini-card" style={{ marginTop: "16px" }}>
              <span className="eyebrow">SAVED HISTORY ({history.length})</span>
              <div className="select-wrap" style={{ marginTop: "8px" }}>
                <select
                  value={activePortfolio?.id || ""}
                  onChange={(e) => loadPortfolioDetails(Number(e.target.value))}
                >
                  {history.map((item) => (
                    <option key={item.id} value={item.id}>
                      #{item.id} · {item.optimization_mode} · {formatMoney(item.investment_amount)} (Score {item.risk_score}/10
                      {item.created_at ? ` · ${formatDateTime(item.created_at)}` : ""})
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Optimization Results & Allocations */}
        <div className="portfolio-results-stack">
          {loadingHistory && !activePortfolio ? (
            <div className="loading-card content-card">
              <span className="spinner" /> Loading saved portfolios…
            </div>
          ) : activePortfolio ? (
            <>
              {/* Key ML Performance Metrics Banner */}
              <div className="portfolio-metrics-card content-card">
                <div className="card-heading">
                  <div>
                    <span className="eyebrow">ML OPTIMIZATION METRICS</span>
                    <h2>Risk &amp; Return Projections</h2>
                    <p className="tiny-muted">
                      {activePortfolio.method}
                      {activePortfolio.created_at && (
                        <> · Generated {formatDateTime(activePortfolio.created_at)}</>
                      )}
                    </p>
                  </div>
                  <span className="opt-mode-tag">
                    {OPTIMIZATION_MODES.find((m) => m.value === activePortfolio.optimization_mode)?.label ||
                      activePortfolio.optimization_mode}
                  </span>
                </div>

                <div className="ml-metrics-grid">
                  <div className="metric-box">
                    <span className="metric-label">EXPECTED ANNUAL RETURN</span>
                    <strong className="metric-primary">
                      {formatPercent(activePortfolio.expected_annual_return_pct)}
                    </strong>
                    <span className="metric-sub">Forecasted aggregate yield</span>
                  </div>

                  <div className="metric-box">
                    <span className="metric-label">ANNUAL VOLATILITY</span>
                    <strong>{formatPercent(activePortfolio.expected_annual_volatility_pct)}</strong>
                    <span className="metric-sub">Standard deviation (σ)</span>
                  </div>

                  <div className="metric-box">
                    <span className="metric-label">SHARPE RATIO</span>
                    <strong className="metric-highlight">
                      {Number(activePortfolio.sharpe_ratio || 0).toFixed(2)}
                    </strong>
                    <span className="metric-sub">Excess return / risk</span>
                  </div>

                  <div className="metric-box">
                    <span className="metric-label">1-MONTH 99% VaR</span>
                    <strong>{formatPercent(activePortfolio.value_at_risk_1m_99pct)}</strong>
                    <span className="metric-sub">
                      95% VaR: {formatPercent(activePortfolio.value_at_risk_1m_95pct)}
                      {activePortfolio.conditional_var_1m_95pct != null &&
                        ` · 95% CVaR: ${formatPercent(activePortfolio.conditional_var_1m_95pct)}`}
                    </span>
                  </div>
                </div>

                {activePortfolio.var_99_constraint_status && (
                  <div className="var-status-pill">
                    <span>🛡️ VaR 99% Constraint:</span>
                    <strong>{activePortfolio.var_99_constraint_status}</strong>
                  </div>
                )}
              </div>

              {/* Asset Allocation Distribution Visualizer */}
              <div className="content-card">
                <div className="card-heading">
                  <div>
                    <span className="eyebrow">RECOMMENDED DISTRIBUTION</span>
                    <h2>Asset Class Weights</h2>
                  </div>
                  <span className="total-cap-badge">
                    Total: {formatMoney(activePortfolio.investment_amount)}
                  </span>
                </div>

                <div className="allocation-bar-visual-large">
                  {allocations.map((alloc) => {
                    const meta = ASSET_META[alloc.asset_code] || {
                      name: alloc.asset_name || alloc.asset_code,
                      color: "#477451",
                    };
                    const wt = Number(alloc.weight_percent || 0);
                    if (wt <= 0) return null;
                    return (
                      <div
                        key={alloc.asset_code}
                        className="alloc-bar-segment"
                        style={{
                          width: `${wt}%`,
                          backgroundColor: meta.color,
                        }}
                        title={`${meta.name}: ${wt.toFixed(2)}% (${formatMoney(alloc.allocated_amount)})`}
                      >
                        {wt >= 12 && `${wt.toFixed(1)}%`}
                      </div>
                    );
                  })}
                </div>

                <div className="holdings-table-wrap" style={{ marginTop: "24px" }}>
                  <table className="holdings-table">
                    <thead>
                      <tr>
                        <th>Asset Class</th>
                        <th>Category</th>
                        <th>Weight</th>
                        <th>Target Allocation</th>
                        <th>ML Forecast</th>
                      </tr>
                    </thead>
                    <tbody>
                      {allocations.map((alloc) => {
                        const meta = ASSET_META[alloc.asset_code] || {
                          name: alloc.asset_name || alloc.asset_code,
                          category: alloc.category || "Asset",
                          icon: "•",
                          color: "#477451",
                        };
                        const wt = Number(alloc.weight_percent || 0);
                        const amt = Number(alloc.allocated_amount || 0);
                        const ret = Number(alloc.ml_expected_annual_return_pct || 0);

                        return (
                          <tr key={alloc.asset_code}>
                            <td>
                              <div className="holding-name-cell">
                                <span className="holding-icon" style={{ color: meta.color }}>
                                  {meta.icon}
                                </span>
                                <div className="asset-name-stack">
                                  <strong>{alloc.asset_name || meta.name}</strong>
                                  <span className="asset-code-chip">{alloc.asset_code}</span>
                                </div>
                              </div>
                            </td>
                            <td>
                              <span className="asset-badge badge-default">
                                {alloc.category || meta.category}
                              </span>
                              {alloc.risk_level && (
                                <small className="risk-level-sub">{alloc.risk_level}</small>
                              )}
                            </td>
                            <td>
                              <div className="weight-display">
                                <span
                                  className="weight-color-dot"
                                  style={{ backgroundColor: meta.color }}
                                />
                                <strong>{wt.toFixed(2)}%</strong>
                              </div>
                            </td>
                            <td>
                              <strong className="holding-val-text">{formatMoney(amt)}</strong>
                            </td>
                            <td>
                              <span className="ret-badge">{formatPercent(ret)}</span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {comparison && Array.isArray(comparison.items) && comparison.items.length > 0 && (
                <div className="content-card">
                  <div className="card-heading">
                    <div>
                      <span className="eyebrow">HOLDINGS COMPARISON &amp; DRIFT</span>
                      <h2>Current vs. Recommended</h2>
                    </div>
                    <div className="comparison-badges">
                      <span className="total-cap-badge">
                        Recorded Net Worth: {formatMoney(comparison.net_worth)}
                      </span>
                      {rebalance?.has_holdings && (
                        <span
                          className={`rebalance-status-badge ${
                            rebalance.rebalance_triggered ? "rebalance-alert" : "rebalance-ok"
                          }`}
                        >
                          {rebalance.rebalance_triggered
                            ? `Rebalance Suggested (Max Drift ${Number(rebalance.max_drift_pct ?? 0).toFixed(1)}%)`
                            : `Within ${Number(rebalance.threshold_pct ?? 5).toFixed(0)}% Drift Tolerance`}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="holdings-table-wrap">
                    <table className="holdings-table">
                      <thead>
                        <tr>
                          <th>Asset Code</th>
                          <th>Current Holdings</th>
                          <th>Recommended</th>
                          <th>Difference</th>
                          {rebalance?.has_holdings && <th>Drift / Action</th>}
                        </tr>
                      </thead>
                      <tbody>
                        {comparison.items.map((item) => {
                          const diff = Number(item.difference || 0);
                          const inst = Array.isArray(rebalance?.instructions)
                            ? rebalance.instructions.find((i) => i.asset_code === item.asset_code)
                            : null;
                          return (
                            <tr key={item.asset_code}>
                              <td>
                                <strong>{item.asset_code}</strong>
                              </td>
                              <td>{formatMoney(item.current_value)}</td>
                              <td>{formatMoney(item.recommended_value)}</td>
                              <td>
                                <strong style={{ color: diff >= 0 ? "var(--green)" : "#9c3d28" }}>
                                  {diff >= 0 ? "+" : ""}
                                  {formatMoney(diff)}
                                </strong>
                              </td>
                              {rebalance?.has_holdings && (
                                <td>
                                  {inst ? (
                                    <div className="rebalance-action-cell">
                                      <span
                                        className={`trade-pill trade-${String(inst.action || "HOLD").toLowerCase()}`}
                                      >
                                        {inst.action}
                                        {inst.action !== "HOLD" && ` ${formatMoney(inst.trade_amount)}`}
                                      </span>
                                      <small className="tiny-muted">
                                        {Number(inst.current_weight_pct).toFixed(1)}% →{" "}
                                        {Number(inst.target_weight_pct).toFixed(1)}% (
                                        {inst.drift_pct >= 0 ? "+" : ""}
                                        {Number(inst.drift_pct).toFixed(1)}pp)
                                      </small>
                                    </div>
                                  ) : (
                                    "—"
                                  )}
                                </td>
                              )}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {(loadingInsights || insights) && (
                <div className="content-card ml-insights-card">
                  <div className="card-heading">
                    <div>
                      <span className="eyebrow">ADVANCED ML ANALYTICS</span>
                      <h2>Risk, Stress-Testing &amp; Explainability</h2>
                    </div>
                    {loadingInsights && (
                      <span className="tiny-muted">
                        <span className="spinner" style={{ width: 12, height: 12 }} /> Analyzing…
                      </span>
                    )}
                  </div>

                  {insights && (
                    <>
                      <div className="insight-tabs" role="tablist" aria-label="ML Portfolio Insights">
                        {[
                          { id: "tail_inflation", label: "Tail Risk & Inflation" },
                          { id: "crisis", label: "2020 COVID Stress Test" },
                          { id: "xai", label: "XAI Return Drivers" },
                          { id: "hrp", label: "HRP Benchmark" },
                        ].map((tab) => (
                          <button
                            key={tab.id}
                            type="button"
                            role="tab"
                            aria-selected={activeInsightTab === tab.id}
                            className={`filter-pill ${
                              activeInsightTab === tab.id ? "filter-pill-active" : ""
                            }`}
                            onClick={() => setActiveInsightTab(tab.id)}
                          >
                            {tab.label}
                          </button>
                        ))}
                      </div>

                      {activeInsightTab === "tail_inflation" && (
                        <div className="insight-tab-panel">
                          {insights.tail_risk && (
                            <div>
                              <span className="eyebrow">CORNISH-FISHER NON-GAUSSIAN TAIL RISK (95% DAILY)</span>
                              <div className="ml-metrics-grid" style={{ marginTop: "10px" }}>
                                <div className="metric-box">
                                  <span className="metric-label">MODIFIED VaR (mVaR)</span>
                                  <strong>{(Number(insights.tail_risk.modified_var || 0) * 100).toFixed(2)}%</strong>
                                  <span className="metric-sub">
                                    Gaussian VaR: {(Number(insights.tail_risk.gaussian_var || 0) * 100).toFixed(2)}%
                                  </span>
                                </div>
                                <div className="metric-box">
                                  <span className="metric-label">EXPECTED SHORTFALL (CVaR)</span>
                                  <strong>
                                    {(Number(insights.tail_risk.cvar_expected_shortfall || 0) * 100).toFixed(2)}%
                                  </strong>
                                  <span className="metric-sub">
                                    Empirical VaR: {(Number(insights.tail_risk.empirical_var || 0) * 100).toFixed(2)}%
                                  </span>
                                </div>
                                <div className="metric-box">
                                  <span className="metric-label">SKEWNESS</span>
                                  <strong>{Number(insights.tail_risk.skewness || 0).toFixed(3)}</strong>
                                  <span className="metric-sub">Negative = left tail skew</span>
                                </div>
                                <div className="metric-box">
                                  <span className="metric-label">EXCESS KURTOSIS</span>
                                  <strong>{Number(insights.tail_risk.excess_kurtosis || 0).toFixed(3)}</strong>
                                  <span className="metric-sub">&gt; 0 indicates fat tails</span>
                                </div>
                              </div>
                            </div>
                          )}

                          {insights.inflation && (
                            <div className="inflation-panel">
                              <div className="inflation-panel-header">
                                <div>
                                  <span className="eyebrow">
                                    FISHER INFLATION PROJECTION ({insights.inflation.horizon_years}-YR HORIZON)
                                  </span>
                                  <p className="tiny-muted" style={{ margin: "4px 0 0" }}>
                                    Nominal return {insights.inflation.nominal_annual_return_pct}% vs. CPI{" "}
                                    {insights.inflation.cpi_inflation_rate_pct}% →{" "}
                                    <strong>
                                      Real Return {insights.inflation.exact_real_annual_return_pct}% p.a.
                                    </strong>
                                  </p>
                                </div>
                                <div className="cpi-control">
                                  <label htmlFor="cpi-input">CPI %:</label>
                                  <input
                                    id="cpi-input"
                                    type="number"
                                    step="0.5"
                                    min="0"
                                    max="15"
                                    value={cpiRate}
                                    onChange={(e) => setCpiRate(e.target.value)}
                                  />
                                  <button
                                    type="button"
                                    className="preset-chip"
                                    onClick={() => loadPortfolioAnalytics(activePortfolio.id, cpiRate)}
                                  >
                                    Apply
                                  </button>
                                </div>
                              </div>
                              <div className="ml-metrics-grid" style={{ marginTop: "12px" }}>
                                <div className="metric-box">
                                  <span className="metric-label">NOMINAL FUTURE WEALTH</span>
                                  <strong>{formatMoney(insights.inflation.nominal_terminal_wealth_inr)}</strong>
                                  <span className="metric-sub">
                                    {insights.inflation.wealth_multiplier_nominal}× capital
                                  </span>
                                </div>
                                <div className="metric-box">
                                  <span className="metric-label">REAL PURCHASING POWER</span>
                                  <strong className="metric-primary">
                                    {formatMoney(insights.inflation.real_terminal_wealth_inr)}
                                  </strong>
                                  <span className="metric-sub">
                                    {insights.inflation.purchasing_power_retention_pct}% retained
                                  </span>
                                </div>
                                <div className="metric-box">
                                  <span className="metric-label">INFLATION DRAG</span>
                                  <strong className="pnl-neg-val">
                                    {formatMoney(insights.inflation.inflation_drag_loss_inr)}
                                  </strong>
                                  <span className="metric-sub">Purchasing power erosion</span>
                                </div>
                                <div className="metric-box">
                                  <span className="metric-label">REAL MULTIPLIER</span>
                                  <strong>{insights.inflation.wealth_multiplier_real}×</strong>
                                  <span className="metric-sub">Today&apos;s rupee equivalent</span>
                                </div>
                              </div>
                            </div>
                          )}
                        </div>
                      )}

                      {activeInsightTab === "crisis" && insights.crisis_stress_test && (
                        <div className="insight-tab-panel">
                          <div className="crisis-header">
                            <div>
                              <strong>{insights.crisis_stress_test.crisis_name}</strong>
                              <p className="tiny-muted" style={{ margin: "4px 0 0" }}>
                                {insights.crisis_stress_test.description} (
                                {insights.crisis_stress_test.start_date} to{" "}
                                {insights.crisis_stress_test.end_date})
                              </p>
                            </div>
                            <span
                              className={`rebalance-status-badge ${
                                String(insights.crisis_stress_test.stress_test_result || "").startsWith("PASS")
                                  ? "rebalance-ok"
                                  : "rebalance-alert"
                              }`}
                            >
                              {insights.crisis_stress_test.stress_test_result}
                            </span>
                          </div>
                          <div className="ml-metrics-grid" style={{ marginTop: "14px" }}>
                            <div className="metric-box">
                              <span className="metric-label">PORTFOLIO MAX DRAWDOWN</span>
                              <strong>
                                -{Number(insights.crisis_stress_test.portfolio_max_drawdown_pct || 0).toFixed(2)}%
                              </strong>
                              <span className="metric-sub">Peak-to-trough decline</span>
                            </div>
                            <div className="metric-box">
                              <span className="metric-label">100% NIFTY BENCHMARK DD</span>
                              <strong className="pnl-neg-val">
                                -{Number(insights.crisis_stress_test.benchmark_max_drawdown_pct || 0).toFixed(2)}%
                              </strong>
                              <span className="metric-sub">Unhedged equity crash</span>
                            </div>
                            <div className="metric-box">
                              <span className="metric-label">CAPITAL PRESERVED</span>
                              <strong className="metric-primary">
                                +
                                {Number(
                                  insights.crisis_stress_test.capital_preserved_drawdown_reduction_pct || 0
                                ).toFixed(2)}
                                %
                              </strong>
                              <span className="metric-sub">Drawdown reduction</span>
                            </div>
                            <div className="metric-box">
                              <span className="metric-label">CRISIS TOTAL RETURN</span>
                              <strong>
                                {Number(insights.crisis_stress_test.portfolio_cumulative_return_pct || 0) >= 0
                                  ? "+"
                                  : ""}
                                {Number(insights.crisis_stress_test.portfolio_cumulative_return_pct || 0).toFixed(2)}%
                              </strong>
                              <span className="metric-sub">
                                Nifty:{" "}
                                {Number(insights.crisis_stress_test.benchmark_cumulative_return_pct || 0).toFixed(2)}%
                              </span>
                            </div>
                          </div>
                        </div>
                      )}

                      {activeInsightTab === "xai" && Array.isArray(insights.xai_explanations) && (
                        <div className="insight-tab-panel xai-list">
                          {insights.xai_explanations.map((item) => (
                            <div className="xai-asset-card" key={item.asset_name}>
                              <div className="xai-asset-head">
                                <strong>{ASSET_META[item.asset_name]?.name || item.asset_name}</strong>
                                {item.predicted_annual_return_pct != null && (
                                  <span className="ret-badge">
                                    {Number(item.predicted_annual_return_pct) >= 0 ? "+" : ""}
                                    {Number(item.predicted_annual_return_pct).toFixed(2)}% p.a.
                                  </span>
                                )}
                              </div>
                              <p className="xai-narrative">&ldquo;{item.explanation}&rdquo;</p>
                              <div className="xai-drivers">
                                {(item.top_drivers || []).map((d) => (
                                  <div className="xai-driver-row" key={d.feature_name}>
                                    <span className="xai-driver-name">{d.display_name}</span>
                                    <div className="xai-driver-bar-track">
                                      <div
                                        className="xai-driver-bar-fill"
                                        style={{ width: `${Math.min(100, Number(d.weight_share_pct || 0))}%` }}
                                      />
                                    </div>
                                    <span
                                      className={`trade-pill ${
                                        d.signal_direction === "bullish" ? "trade-buy" : "trade-sell"
                                      }`}
                                    >
                                      {d.signal_direction} ({Number(d.weight_share_pct || 0).toFixed(0)}%)
                                    </span>
                                  </div>
                                ))}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      {activeInsightTab === "hrp" && insights.hrp_benchmark && (
                        <div className="insight-tab-panel">
                          <p className="tiny-muted" style={{ marginBottom: "12px" }}>
                            Compares your active portfolio allocation against{" "}
                            <strong>Hierarchical Risk Parity (HRP)</strong> clustering weights (which avoid
                            covariance matrix inversion).
                          </p>
                          <div className="holdings-table-wrap">
                            <table className="holdings-table">
                              <thead>
                                <tr>
                                  <th>Asset Class</th>
                                  <th>Active Portfolio</th>
                                  <th>HRP Benchmark</th>
                                  <th>Difference</th>
                                </tr>
                              </thead>
                              <tbody>
                                {allocations.map((alloc) => {
                                  const activeWt = Number(alloc.weight_percent || 0);
                                  const hrpWt = Number(insights.hrp_benchmark[alloc.asset_code] ?? 0);
                                  const delta = activeWt - hrpWt;
                                  return (
                                    <tr key={alloc.asset_code}>
                                      <td>
                                        <strong>{ASSET_META[alloc.asset_code]?.name || alloc.asset_code}</strong>
                                      </td>
                                      <td>{activeWt.toFixed(2)}%</td>
                                      <td>{hrpWt.toFixed(2)}%</td>
                                      <td>
                                        <strong style={{ color: delta >= 0 ? "var(--green)" : "#9c3d28" }}>
                                          {delta >= 0 ? "+" : ""}
                                          {delta.toFixed(2)}pp
                                        </strong>
                                      </td>
                                    </tr>
                                  );
                                })}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="empty-state content-card">
              <span className="empty-icon">📈</span>
              <h3>No portfolio generated yet</h3>
              <p>
                Configure your capital amount and select an optimization mode on the left to generate
                your personalized asset distribution.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
