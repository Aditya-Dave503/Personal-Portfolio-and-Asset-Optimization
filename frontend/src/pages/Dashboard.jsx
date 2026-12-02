import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useAuth } from "../context/AuthContext.jsx";
import { analyticsApi, goalsApi, riskApi, holdingsApi, portfoliosApi, mlopsApi } from "../services/api.js";
import Notice from "../components/Notice.jsx";

const ASSET_LABELS = {
  NIFTY_EQUITIES: { label: "Nifty 50 Equities", icon: "📈" },
  MUTUAL_FUNDS: { label: "Mutual Funds", icon: "💼" },
  MCX_GOLD: { label: "MCX / Sovereign Gold", icon: "🪙" },
  GOVT_10Y_GSEC: { label: "10Y Govt Bonds", icon: "🏛️" },
};

const CATEGORY_NAMES = {
  retirement: "Retirement",
  house_down_payment: "Home Down Payment",
  higher_education: "Higher Education",
  other: "Other Milestone",
};

const CATEGORY_ICONS = {
  retirement: "◷",
  house_down_payment: "⌂",
  higher_education: "🎓",
  other: "↗",
};

function formatMoney(amount) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(Number(amount || 0));
}

function getRelativeTimeDescription(targetDateStr) {
  if (!targetDateStr) return "";
  const now = new Date();
  const target = new Date(`${targetDateStr}T00:00:00`);
  const diffMs = target.getTime() - now.getTime();
  const diffDays = Math.ceil(diffMs / (1000 * 60 * 60 * 24));

  if (diffDays <= 0) return "Due today or past target";
  if (diffDays < 30) return `${diffDays} day${diffDays === 1 ? "" : "s"} left`;

  const months = Math.floor(diffDays / 30.4375);
  const years = Math.floor(months / 12);
  const remMonths = months % 12;

  if (years > 0 && remMonths > 0) {
    return `${years}y ${remMonths}m runway`;
  }
  if (years > 0) {
    return `${years} year${years === 1 ? "" : "s"} runway`;
  }
  return `${months} month${months === 1 ? "" : "s"} runway`;
}

export default function Dashboard() {
  const { token, user } = useAuth();
  const [goals, setGoals] = useState([]);
  const [risk, setRisk] = useState(null);
  const [holdings, setHoldings] = useState([]);
  const [latestPortfolio, setLatestPortfolio] = useState(null);
  const [marketOutlook, setMarketOutlook] = useState(null);
  const [mlopsSettings, setMlopsSettings] = useState(null);
  const [mlopsBusy, setMlopsBusy] = useState(false);
  const [mlopsNotice, setMlopsNotice] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");

    Promise.all([
      goalsApi.list(token).catch((e) => {
        throw new Error(`Unable to load goals: ${e.message}`);
      }),
      riskApi.getMine(token).catch((e) => {
        if (e.status === 404) return null;
        throw new Error(`Unable to load risk profile: ${e.message}`);
      }),
      holdingsApi.list(token).catch(() => []),
      portfoliosApi.list(token).catch(() => []),
      analyticsApi.getMarketOutlook(token).catch(() => null),
      mlopsApi.getSettings(token).catch(() => null),
    ])
      .then(([g, r, h, p, outlook, m]) => {
        if (active) {
          setGoals(Array.isArray(g) ? g : []);
          setRisk(r);
          setHoldings(Array.isArray(h) ? h : []);
          if (Array.isArray(p) && p.length > 0) {
            setLatestPortfolio(p[0]);
          }
          setMarketOutlook(outlook);
          setMlopsSettings(m);
        }
      })
      .catch((e) => {
        if (active) setError(e.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [token]);

  const totalTarget = goals.reduce((sum, goal) => sum + Number(goal.target_amount || 0), 0);
  const totalHoldingsCurrent = holdings.reduce(
    (sum, h) => sum + Number(h.current_value ?? h.purchase_value ?? 0),
    0
  );
  const totalHoldingsPurchase = holdings.reduce(
    (sum, h) => sum + Number(h.purchase_value ?? 0),
    0
  );
  const totalHoldingsPnL = totalHoldingsCurrent - totalHoldingsPurchase;
  const userName = user?.email ? user.email.split("@")[0] : "Investor";

  // Find nearest upcoming goal
  const upcomingGoals = [...goals].sort(
    (a, b) => new Date(a.target_date) - new Date(b.target_date)
  );
  const nearestGoal = upcomingGoals[0];

  // Category breakdown
  const categoryCounts = goals.reduce((acc, goal) => {
    acc[goal.category] = (acc[goal.category] || 0) + 1;
    return acc;
  }, {});

  // Determine risk profile style
  let riskStyleName = "Not Set";
  if (risk) {
    const score = risk.calculated_risk_score != null ? Number(risk.calculated_risk_score) : null;
    if (score !== null) {
      if (score <= 3) riskStyleName = "Conservative (Capital Preservation)";
      else if (score <= 7) riskStyleName = "Moderate (Balanced Growth)";
      else riskStyleName = "Aggressive (High Growth)";
    } else {
      const horizon = Number(risk.investment_horizon_years || 5);
      if (horizon <= 3) riskStyleName = "Conservative (Capital Preservation)";
      else if (horizon <= 8) riskStyleName = "Moderate (Balanced Growth)";
      else riskStyleName = "Aggressive (High Growth)";
    }
  }

  const handleToggleAutoUpdate = async () => {
    if (!mlopsSettings || mlopsBusy) return;
    setMlopsBusy(true);
    setMlopsNotice("");
    try {
      const updated = await mlopsApi.updateSettings(token, {
        auto_update_enabled: !mlopsSettings.auto_update_enabled,
      });
      setMlopsSettings(updated);
      setMlopsNotice(
        updated.auto_update_enabled
          ? "Automatic daily market sync & retraining enabled."
          : "Automatic daily market sync paused."
      );
    } catch (e) {
      setError(e.message);
    } finally {
      setMlopsBusy(false);
    }
  };

  const handleManualSync = async () => {
    if (mlopsBusy) return;
    setMlopsBusy(true);
    setMlopsNotice("");
    try {
      const res = await mlopsApi.syncNow(token, {
        force_retrain: true,
        fetch_live: true,
        run_sync: false,
      });
      setMlopsNotice(res.message || "Market sync queued.");
      const refreshed = await mlopsApi.getSettings(token).catch(() => null);
      if (refreshed) setMlopsSettings(refreshed);
    } catch (e) {
      setError(e.message);
    } finally {
      setMlopsBusy(false);
    }
  };

  return (
    <div className="dashboard-page section-wrap">
      <div className="dashboard-welcome">
        <div>
          <span className="eyebrow">YOUR FINANCIAL OVERVIEW</span>
          <h1>
            Good to see you, <em>{userName}.</em>
          </h1>
          <p className="muted">
            Here is a snapshot of your active financial goals and current investment preferences.
          </p>
        </div>
        <div className="dashboard-date-chip">
          <span className="date-dot" /> Portfolio Overview
        </div>
      </div>

      <Notice type="error" onClose={() => setError("")}>
        {error}
      </Notice>

      {loading ? (
        <div className="loading-card">
          <span className="spinner" /> Loading your financial overview…
        </div>
      ) : (
        <>
          {/* Main 4-Card Stats Grid */}
          <div className="stats-grid">
            <article className="stat-card stat-primary">
              <span className="stat-label">RECORDED HOLDINGS</span>
              <strong>{formatMoney(totalHoldingsCurrent)}</strong>
              <span className="stat-caption">
                {holdings.length} asset(s) tracked
                {holdings.length > 0 &&
                  ` · P&L ${totalHoldingsPnL >= 0 ? "+" : ""}${formatMoney(totalHoldingsPnL)}`}
              </span>
              <span className="stat-watermark">₹</span>
            </article>

            <article className="stat-card">
              <span className="stat-label">FINANCIAL GOALS</span>
              <strong>{goals.length}</strong>
              <span className="stat-caption">Total Target: {formatMoney(totalTarget)}</span>
              <span className="stat-watermark">◎</span>
            </article>

            <article className="stat-card">
              <span className="stat-label">ML OPTIMIZED PORTFOLIO</span>
              <strong className="stat-word">
                {latestPortfolio ? formatMoney(latestPortfolio.investment_amount) : "Not Generated"}
              </strong>
              <span className="stat-caption">
                {latestPortfolio
                  ? `${Number(latestPortfolio.expected_annual_return_pct || 0).toFixed(2)}% Exp. Return · Sharpe ${Number(latestPortfolio.sharpe_ratio || 0).toFixed(2)}`
                  : "Run optimizer to get asset allocation"}
              </span>
              <span className="stat-watermark">↗</span>
            </article>

            <article className="stat-card">
              <span className="stat-label">RISK PROFILE</span>
              <strong className="stat-word">
                {risk ? (risk.calculated_risk_score ? `Score ${risk.calculated_risk_score}/10` : "Configured") : "Not Set"}
              </strong>
              <span className="stat-caption">
                {risk
                  ? `${risk.investment_horizon_years}-Yr Horizon · Max Loss ${formatMoney(risk.max_loss_amount)}${
                      risk.max_loss_percentage != null
                        ? ` (${Number(risk.max_loss_percentage).toFixed(1)}%)`
                        : ""
                    }`
                  : "Required to personalize asset allocation"}
              </span>
              <span className="stat-watermark">⌁</span>
            </article>
          </div>

          {/* Quick Actions Bar */}
          <div className="dashboard-actions-bar">
            <div className="action-buttons-group">
              <Link to="/portfolio" className="button button-small">
                Optimize Portfolio <span>↗</span>
              </Link>
              <Link to="/holdings" className="button button-small button-quiet">
                + Record Holding <span>↗</span>
              </Link>
              <Link to="/goals" className="button button-small button-quiet">
                + Add Financial Goal <span>↗</span>
              </Link>
              <Link to="/risk-profile" className="button button-small button-quiet">
                {risk ? "Risk Preferences" : "Set Up Risk"} <span>→</span>
              </Link>
            </div>
            {goals.length > 0 && (
              <div className="quick-category-pills">
                {Object.entries(categoryCounts).map(([cat, count]) => (
                  <span key={cat} className="category-counter-pill">
                    {CATEGORY_ICONS[cat] || "•"} {CATEGORY_NAMES[cat] || cat}: <strong>{count}</strong>
                  </span>
                ))}
              </div>
            )}
          </div>

          <div className="dashboard-columns">
            {/* Left Column: Goals Overview */}
            <section className="content-card">
              <div className="card-heading">
                <div>
                  <span className="eyebrow">YOUR MILESTONES</span>
                  <h2>Financial goals in progress</h2>
                </div>
                <Link to="/goals" className="small-text-link">
                  Manage all goals ({goals.length}) →
                </Link>
              </div>

              {goals.length > 0 ? (
                <>
                  {nearestGoal && (
                    <div className="nearest-goal-strip">
                      <div>
                        <span className="eyebrow">NEXT UPCOMING MILESTONE</span>
                        <strong>{nearestGoal.name}</strong>
                      </div>
                      <div className="nearest-goal-meta">
                        <strong>{formatMoney(nearestGoal.target_amount)}</strong>
                        <span>{getRelativeTimeDescription(nearestGoal.target_date)}</span>
                      </div>
                    </div>
                  )}
                  <div className="goal-preview-list">
                  {goals.slice(0, 5).map((goal) => (
                    <div className="goal-preview" key={goal.id}>
                      <span className={`goal-avatar goal-avatar-${goal.category}`}>
                        {CATEGORY_ICONS[goal.category] || "↗"}
                      </span>
                      <div className="goal-preview-info">
                        <strong>{goal.name}</strong>
                        <span>
                          {CATEGORY_NAMES[goal.category] || goal.category.replaceAll("_", " ")} ·{" "}
                          <em>{getRelativeTimeDescription(goal.target_date)}</em>
                        </span>
                      </div>
                      <div className="goal-preview-amount-block">
                        <strong className="goal-amount">{formatMoney(goal.target_amount)}</strong>
                        <small className="goal-target-date">
                          Target:{" "}
                          {new Date(`${goal.target_date}T00:00:00`).toLocaleDateString("en-IN", {
                            day: "numeric",
                            month: "short",
                            year: "numeric",
                          })}
                        </small>
                      </div>
                    </div>
                  ))}
                  {goals.length > 5 && (
                    <div className="more-goals-note">
                      <Link to="/goals">+ {goals.length - 5} more goal(s) in your full plan →</Link>
                    </div>
                  )}
                  </div>
                </>
              ) : (
                <div className="empty-state">
                  <span className="empty-icon">◎</span>
                  <h3>No goals created yet</h3>
                  <p>
                    Add your first milestone (like a home downpayment or retirement nest egg) to begin structuring your wealth plan.
                  </p>
                  <Link className="button button-small" to="/goals">
                    Add your first goal <span>↗</span>
                  </Link>
                </div>
              )}
            </section>

            {/* Right Column: Risk & Asset Diversification Guidance */}
            <div className="dashboard-side-stack">
              <section className="content-card next-step-card">
                <span className="eyebrow">YOUR RISK PROFILE</span>
                <span className="next-step-icon">{risk ? "✳" : "⌁"}</span>
                <h2>{risk ? "Risk preferences in place" : "Set your comfort zone"}</h2>
                <p>
                  {risk
                    ? `Configured for an investment runway of ${risk.investment_horizon_years} years with a maximum loss tolerance of ${formatMoney(risk.max_loss_amount)}${
                        risk.max_loss_percentage != null
                          ? ` (${Number(risk.max_loss_percentage).toFixed(2)}%)`
                          : ""
                      }.`
                    : "Specify how much market volatility you can comfortably tolerate so your portfolio asset allocation stays aligned with your goals."}
                </p>
                <Link className="text-link" to="/risk-profile">
                  {risk ? "Review risk profile" : "Set up risk profile"} <span>→</span>
                </Link>
                <div className="next-step-foot">
                  {risk ? riskStyleName : "Takes just 1 minute to complete"}
                </div>
              </section>

              {/* Multi-Asset Diversification Guidance */}
              <section className="content-card info-subcard">
                <span className="eyebrow">PORTFOLIO DIVERSIFICATION</span>
                <h3>Target Asset Classes</h3>
                <p className="tiny-muted">
                  Your goals are optimized across 4 balanced asset classes:
                </p>
                <div className="asset-class-chips">
                  <span className="asset-chip">📈 Equities (Nifty 50) — Long-term wealth generation</span>
                  <span className="asset-chip">💼 Mutual Funds — Broad sector diversification</span>
                  <span className="asset-chip">🪙 Sovereign Gold — Inflation hedge &amp; crisis store</span>
                  <span className="asset-chip">🏛️ Government Bonds — Capital security &amp; stable yield</span>
                </div>
                <div style={{ marginTop: "16px" }}>
                  <Link to="/portfolio" className="button button-small button-full">
                    Launch ML Optimizer for These Assets <span>↗</span>
                  </Link>
                </div>
              </section>

              {mlopsSettings && (
                <section className="content-card info-subcard">
                  <div className="mlops-toggle-row">
                    <div>
                      <span className="eyebrow">MARKET DATA &amp; MLOPS</span>
                      <h3>Auto-Update Pipeline</h3>
                    </div>
                    <button
                      type="button"
                      className={`toggle-pill ${mlopsSettings.auto_update_enabled ? "toggle-pill-on" : ""}`}
                      onClick={handleToggleAutoUpdate}
                      disabled={mlopsBusy || !mlopsSettings.can_manage}
                      aria-pressed={mlopsSettings.auto_update_enabled}
                    >
                      {mlopsSettings.auto_update_enabled ? "ON (Daily)" : "OFF (Paused)"}
                    </button>
                  </div>
                  <p className="tiny-muted" style={{ marginTop: "8px" }}>
                    Status: <strong>{mlopsSettings.last_status}</strong>
                    {mlopsSettings.latest_market_date
                      ? ` · Market Data: ${mlopsSettings.latest_market_date}`
                      : ""}
                  </p>
                  {mlopsSettings.last_message && (
                    <p className="tiny-muted" style={{ marginTop: "4px" }}>
                      {mlopsSettings.last_message}
                    </p>
                  )}
                  {mlopsNotice && (
                    <p className="tiny-muted" style={{ marginTop: "6px", color: "var(--accent, #1b6f5b)" }}>
                      {mlopsNotice}
                    </p>
                  )}
                  {mlopsSettings.can_manage ? (
                    <div style={{ marginTop: "12px" }}>
                      <button
                        type="button"
                        className="button button-small button-quiet button-full"
                        onClick={handleManualSync}
                        disabled={mlopsBusy || mlopsSettings.is_running}
                      >
                        {mlopsBusy || mlopsSettings.is_running ? "Syncing..." : "Sync & Retrain Now ↻"}
                      </button>
                    </div>
                  ) : (
                    <p className="tiny-muted" style={{ marginTop: "8px" }}>
                      Schedule and retraining controls are restricted to administrators.
                    </p>
                  )}
                </section>
              )}
            </div>
          </div>

          {marketOutlook && (
            <section className="content-card market-outlook-section">
              <div className="card-heading">
                <div>
                  <span className="eyebrow">ML MARKET INTELLIGENCE</span>
                  <h2>Macro Regime &amp; Live Asset Outlook</h2>
                </div>
                {marketOutlook.regime && (
                  <span
                    className={`regime-pill ${
                      String(marketOutlook.regime.active_regime || "").toLowerCase().includes("bear")
                        ? "regime-bear"
                        : "regime-bull"
                    }`}
                  >
                    {marketOutlook.regime.active_regime} ·{" "}
                    {Number(marketOutlook.regime.low_vol_bull_probability_pct ?? 0).toFixed(1)}% Bull /{" "}
                    {Number(marketOutlook.regime.high_vol_bear_probability_pct ?? 0).toFixed(1)}% Bear
                  </span>
                )}
              </div>

              {marketOutlook.regime && (
                <p className="tiny-muted" style={{ marginTop: "6px" }}>
                  HMM Regime Signal as of {marketOutlook.regime.as_of_date}:{" "}
                  <strong>{marketOutlook.regime.recommended_action}</strong>
                </p>
              )}

              {marketOutlook.forecasts && (
                <div className="outlook-forecast-grid">
                  {Object.entries(marketOutlook.forecasts).map(([code, item]) => {
                    const meta = ASSET_LABELS[code] || { label: code, icon: "•" };
                    const ann = Number(item.predicted_annual_return_percent ?? 0);
                    const m21 = Number(item.predicted_return_percent ?? 0);
                    return (
                      <article className="outlook-forecast-card" key={code}>
                        <div className="outlook-card-top">
                          <span>
                            {meta.icon} <strong>{meta.label}</strong>
                          </span>
                          <small className="tiny-muted">{item.as_of_date}</small>
                        </div>
                        <strong className={ann >= 0 ? "pnl-pos-val" : "pnl-neg-val"}>
                          {ann >= 0 ? "+" : ""}
                          {ann.toFixed(2)}% p.a.
                        </strong>
                        <span className="tiny-muted">
                          21d Forecast: {m21 >= 0 ? "+" : ""}
                          {m21.toFixed(2)}% · CV RMSE {Number(item.model_cv_rmse ?? 0).toFixed(4)}
                        </span>
                      </article>
                    );
                  })}
                </div>
              )}
            </section>
          )}
        </>
      )}
    </div>
  );
}
