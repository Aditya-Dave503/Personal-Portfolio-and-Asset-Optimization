import { useEffect, useState, useMemo } from "react";
import { Link, useSearchParams } from "react-router-dom";
import Notice from "../components/Notice.jsx";
import { portfoliosApi, riskApi } from "../services/api.js";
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

  const [investmentAmount, setInvestmentAmount] = useState(initialAmount);
  const [optimizationMode, setOptimizationMode] = useState("black_litterman");
  const [riskProfile, setRiskProfile] = useState(null);
  const [loadingProfile, setLoadingProfile] = useState(true);

  const [activePortfolio, setActivePortfolio] = useState(null);
  const [allocations, setAllocations] = useState([]);
  const [comparison, setComparison] = useState(null);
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

  async function loadPortfolioDetails(portfolioId) {
    try {
      const [port, comp] = await Promise.all([
        portfoliosApi.get(token, portfolioId),
        portfoliosApi.compare(token, portfolioId).catch(() => null),
      ]);
      setActivePortfolio(port);
      setAllocations(Array.isArray(port?.allocations) ? port.allocations : []);
      setComparison(comp);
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
          <small>({formatMoney(investmentAmount)})</small>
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
                                <div>
                                  <strong>{alloc.asset_name || meta.name}</strong>
                                  <small className="tiny-muted">{alloc.asset_code}</small>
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
                      <span className="eyebrow">HOLDINGS COMPARISON</span>
                      <h2>Current vs. Recommended</h2>
                    </div>
                    <span className="total-cap-badge">
                      Recorded Net Worth: {formatMoney(comparison.net_worth)}
                    </span>
                  </div>
                  <div className="holdings-table-wrap">
                    <table className="holdings-table">
                      <thead>
                        <tr>
                          <th>Asset Code</th>
                          <th>Current Holdings</th>
                          <th>Recommended</th>
                          <th>Difference</th>
                        </tr>
                      </thead>
                      <tbody>
                        {comparison.items.map((item) => {
                          const diff = Number(item.difference || 0);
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
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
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
