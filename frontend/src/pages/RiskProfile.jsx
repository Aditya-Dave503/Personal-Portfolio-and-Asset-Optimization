import { useEffect, useState, useMemo } from "react";
import { Link } from "react-router-dom";
import { riskApi } from "../services/api.js";
import { useAuth } from "../context/AuthContext.jsx";
import Notice from "../components/Notice.jsx";

function formatMoney(amount) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(Number(amount || 0));
}

function getRiskClassification(score, horizonYears) {
  if (score !== null && score !== undefined) {
    const s = Number(score);
    if (s <= 3) return `Score ${s}/10 — Conservative (Capital Preservation)`;
    if (s <= 7) return `Score ${s}/10 — Moderate (Balanced Growth)`;
    return `Score ${s}/10 — Aggressive (High Growth)`;
  }
  const h = Number(horizonYears || 5);
  if (h <= 3) return "Conservative Wealth Preservation";
  if (h <= 8) return "Balanced Growth Portfolio";
  return "Long-Term Appreciation";
}

// Interactive investor style calculation
function calculateInvestorStyle(age, horizon, lossTolerancePct) {
  const ageFactor = Math.max(0, Math.min(1, (70 - age) / 45));
  const horizonFactor = Math.max(0, Math.min(1, horizon / 20));
  const lossFactor = Math.max(0, Math.min(1, (lossTolerancePct - 0.05) / 0.35));

  const compositeScore = 0.3 * ageFactor + 0.4 * horizonFactor + 0.3 * lossFactor;

  if (compositeScore < 0.38) {
    return {
      styleName: "Conservative",
      tagline: "Capital Preservation & Income",
      color: "#35627a",
      equityPct: 20,
      bondsPct: 60,
      goldPct: 20,
      description:
        "Prioritizes protecting your accumulated capital with a strong emphasis on sovereign bonds and gold, with a modest allocation to large-cap equities for inflation defense.",
    };
  } else if (compositeScore < 0.7) {
    return {
      styleName: "Balanced Growth",
      tagline: "Steady Compounding & Stability",
      color: "#2e6945",
      equityPct: 55,
      bondsPct: 30,
      goldPct: 15,
      description:
        "Strikes an optimal balance between equity growth and bond stability, creating reliable long-term wealth while cushioning against sudden market corrections.",
    };
  } else {
    return {
      styleName: "Aggressive Growth",
      tagline: "Maximum Long-Term Compounding",
      color: "#834426",
      equityPct: 75,
      bondsPct: 15,
      goldPct: 10,
      description:
        "Maximizes compounding by giving heavy weight to broad-market equities and growth mutual funds, utilizing your longer runway to ride out temporary volatility.",
    };
  }
}

const LOSS_PCT_PRESETS = [5, 10, 15, 20, 30];
const HORIZON_PRESETS = [1, 3, 5, 7, 10, 15, 20, 25];

export default function RiskProfile() {
  const { token } = useAuth();
  const [profile, setProfile] = useState(null);
  const [editing, setEditing] = useState(false);

  const [refInvestment, setRefInvestment] = useState("100000");
  const [maxLoss, setMaxLoss] = useState("10000");
  const [maxLossPct, setMaxLossPct] = useState("10");
  const [horizon, setHorizon] = useState("5");

  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  // Interactive guide state
  const [guideAge, setGuideAge] = useState(30);
  const [guideHorizon, setGuideHorizon] = useState(10);
  const [guideLossPct, setGuideLossPct] = useState(0.2);

  function hydrateFormFromProfile(data) {
    const lossAmt = Number(data.max_loss_amount || 0);
    const pct = data.max_loss_percentage != null ? Number(data.max_loss_percentage) : null;
    setMaxLoss(lossAmt > 0 ? String(lossAmt) : "");
    setHorizon(String(data.investment_horizon_years ?? "5"));
    if (pct && pct > 0 && lossAmt > 0) {
      setMaxLossPct(String(Number(pct.toFixed(2))));
      setRefInvestment(String(Math.round((lossAmt * 100) / pct)));
    } else {
      setMaxLossPct("");
      setRefInvestment("");
    }
  }

  useEffect(() => {
    let active = true;
    setLoading(true);
    riskApi
      .getMine(token)
      .then((data) => {
        if (active) {
          setProfile(data);
          hydrateFormFromProfile(data);
        }
      })
      .catch((e) => {
        if (active && e.status !== 404) {
          setError(e.message);
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [token]);

  function handleRefInvestmentChange(val) {
    setRefInvestment(val);
    const inv = Number(val);
    const pct = Number(maxLossPct);
    const amt = Number(maxLoss);
    if (inv > 0 && pct > 0 && pct <= 100) {
      setMaxLoss(((inv * pct) / 100).toFixed(2));
    } else if (inv > 0 && amt > 0 && amt <= inv) {
      setMaxLossPct(((amt / inv) * 100).toFixed(2));
    }
  }

  function handleMaxLossAmountChange(val) {
    setMaxLoss(val);
    const amt = Number(val);
    const inv = Number(refInvestment);
    if (inv > 0 && amt > 0) {
      setMaxLossPct(((amt / inv) * 100).toFixed(2));
    }
  }

  function handleMaxLossPctChange(val) {
    setMaxLossPct(val);
    const pct = Number(val);
    const inv = Number(refInvestment);
    if (inv > 0 && pct > 0 && pct <= 100) {
      setMaxLoss(((inv * pct) / 100).toFixed(2));
    }
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
    setSuccess("");

    const lossAmountNum = Number(maxLoss);
    const horizonNum = Number(horizon);
    const refInvNum = Number(refInvestment);
    const pctNum = Number(maxLossPct);

    if (!lossAmountNum || lossAmountNum <= 0) {
      setError("Please enter a valid maximum loss amount greater than zero.");
      return;
    }
    if (!horizonNum || horizonNum < 1 || !Number.isInteger(horizonNum)) {
      setError("Investment horizon must be a whole number of at least 1 year.");
      return;
    }
    if (refInvestment && (!refInvNum || refInvNum <= 0)) {
      setError("Reference investment amount must be greater than zero.");
      return;
    }
    if (refInvNum > 0 && lossAmountNum > refInvNum) {
      setError("Maximum loss amount cannot exceed the reference investment amount.");
      return;
    }
    if (maxLossPct && (pctNum <= 0 || pctNum > 100)) {
      setError("Maximum loss percentage must be between 0.01% and 100%.");
      return;
    }

    const payload = {
      max_loss_amount: lossAmountNum,
      investment_horizon_years: horizonNum,
    };
    if (refInvNum > 0) {
      payload.reference_investment_amount = refInvNum;
    }
    if (pctNum > 0) {
      payload.max_loss_percentage = Number(pctNum.toFixed(2));
    }

    setBusy(true);
    try {
      const result = profile
        ? await riskApi.updateMine(token, payload)
        : await riskApi.create(token, payload);
      setProfile(result);
      hydrateFormFromProfile(result);
      setEditing(false);
      setSuccess(
        profile
          ? "Your risk profile was updated and your ML risk score has been recalculated."
          : "Your risk profile preferences have been successfully saved."
      );
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const guidedResult = useMemo(
    () => calculateInvestorStyle(guideAge, guideHorizon, guideLossPct),
    [guideAge, guideHorizon, guideLossPct]
  );

  if (loading) {
    return (
      <div className="center-state">
        <span className="spinner" /> Loading your risk preferences…
      </div>
    );
  }

  const showForm = !profile || editing;

  return (
    <div className="section-wrap inner-page risk-page">
      <div className="page-heading">
        <span className="eyebrow">PORTFOLIO COMFORT ZONE</span>
        <h1>
          Risk <em>profile.</em>
        </h1>
        <p>
          Investing with clarity starts by defining your boundaries. Tell us how much market volatility
          you can comfortably tolerate and your intended investment timeframe.
        </p>
      </div>

      <Notice type="error" onClose={() => setError("")}>
        {error}
      </Notice>
      <Notice type="success" onClose={() => setSuccess("")}>
        {success}
      </Notice>

      <div className="risk-content-grid">
        {!showForm && profile ? (
          <div className="profile-result content-card">
            <div className="result-top">
              <span className="result-icon">⌁</span>
              <div>
                <span className="eyebrow">YOUR PREFERENCES</span>
                <h2>Your profile is active</h2>
                <span className="badge-record-id">Active Configuration</span>
              </div>
            </div>

            <div className="profile-values">
              <div className="profile-stat-box">
                <span className="box-label">MAXIMUM COMFORTABLE LOSS</span>
                <strong>{formatMoney(profile.max_loss_amount)}</strong>
                <span className="box-caption">
                  {profile.max_loss_percentage != null
                    ? `${Number(profile.max_loss_percentage).toFixed(2)}% loss tolerance`
                    : "Fixed rupee drawdown limit"}
                </span>
              </div>
              <div className="profile-stat-box">
                <span className="box-label">INVESTMENT TIME HORIZON</span>
                <strong>
                  {profile.investment_horizon_years} year{profile.investment_horizon_years === 1 ? "" : "s"}
                </strong>
                <span className="box-caption">Liquidity runway</span>
              </div>
              <div className="profile-stat-box">
                <span className="box-label">ML RISK SCORE</span>
                <strong style={{ color: "var(--green)" }}>
                  {profile.calculated_risk_score ? `${profile.calculated_risk_score} / 10` : "Calibrated"}
                </strong>
                <span className="box-caption">Model-calibrated risk</span>
              </div>
            </div>

            <div className="score-explanation-card">
              <div className="score-header">
                <span className="score-badge">ML Model Calibrated</span>
                <span className="score-tier-label">
                  {getRiskClassification(profile.calculated_risk_score, profile.investment_horizon_years)}
                </span>
              </div>
              <p className="score-text">
                Your portfolio allocations are personalized according to these limits.
                {profile.max_loss_percentage != null
                  ? ` Your ${Number(profile.max_loss_percentage).toFixed(2)}% maximum loss boundary scales automatically with the capital amount you optimize.`
                  : " You can edit your profile at any time to set a percentage loss tolerance and recalculate your ML risk score."}
              </p>
            </div>

            <div className="profile-actions-row">
              <button
                type="button"
                className="button"
                onClick={() => {
                  hydrateFormFromProfile(profile);
                  setError("");
                  setSuccess("");
                  setEditing(true);
                }}
              >
                Edit Risk Profile <span>✎</span>
              </button>
              <Link to="/portfolio" className="button button-quiet">
                Launch Portfolio Optimizer <span>↗</span>
              </Link>
              <Link to="/holdings" className="button button-quiet">
                Record Holdings <span>→</span>
              </Link>
            </div>
          </div>
        ) : (
          <div className="form-card content-card">
            <div className="form-progress">
              <span className="progress-active" />
              <span className="progress-active" />
              <span />
            </div>

            <span className="eyebrow">{profile ? "UPDATE PREFERENCES" : "RISK BOUNDARIES"}</span>
            <h2>{profile ? "Edit your risk profile" : "Set your comfort zone"}</h2>
            <p className="muted">
              {profile
                ? "Update your investment horizon, reference investment amount, or loss limit to recalculate your ML risk score."
                : "Specify your planned investment amount, maximum acceptable loss, and time horizon."}
            </p>

            <form className="form-stack" onSubmit={submit}>
              <label>
                Planned Investment Amount (Optional Reference)
                <span className="label-help">
                  Used to keep your maximum loss amount and percentage synchronized.
                </span>
                <div className="input-with-prefix">
                  <span>₹</span>
                  <input
                    type="number"
                    min="1"
                    step="0.01"
                    value={refInvestment}
                    onChange={(e) => handleRefInvestmentChange(e.target.value)}
                    placeholder="e.g. 100000"
                  />
                </div>
              </label>

              <label>
                Maximum Loss Percentage (%)
                <span className="label-help">
                  Percentage of portfolio capital you can tolerate losing in an adverse month.
                </span>
                <div className="input-with-prefix">
                  <span>%</span>
                  <input
                    type="number"
                    min="0.01"
                    max="100"
                    step="0.01"
                    value={maxLossPct}
                    onChange={(e) => handleMaxLossPctChange(e.target.value)}
                    placeholder="e.g. 10"
                  />
                </div>
              </label>

              <div className="presets-container">
                <span className="presets-label">Quick loss %:</span>
                <div className="preset-chips">
                  {LOSS_PCT_PRESETS.map((pct) => (
                    <button
                      type="button"
                      key={pct}
                      className={`preset-chip ${Number(maxLossPct) === pct ? "preset-chip-active" : ""}`}
                      onClick={() => handleMaxLossPctChange(String(pct))}
                    >
                      {pct}%
                    </button>
                  ))}
                </div>
              </div>

              <label>
                Maximum Acceptable Loss Amount
                <span className="label-help">
                  Rupee equivalent (= Investment Amount × Loss % / 100).
                </span>
                <div className="input-with-prefix">
                  <span>₹</span>
                  <input
                    type="number"
                    min="1"
                    step="0.01"
                    value={maxLoss}
                    onChange={(e) => handleMaxLossAmountChange(e.target.value)}
                    placeholder="e.g. 10000"
                    required
                  />
                </div>
              </label>

              <label>
                Investment Time Horizon
                <span className="label-help">
                  How many years do you plan to remain invested before withdrawing?
                </span>
                <div className="select-wrap">
                  <select value={horizon} onChange={(e) => setHorizon(e.target.value)} required>
                    {HORIZON_PRESETS.map((yr) => (
                      <option key={yr} value={yr}>
                        {yr} {yr === 1 ? "year" : "years"} ({yr <= 3 ? "Short-term" : yr <= 7 ? "Medium-term" : "Long-term"})
                      </option>
                    ))}
                  </select>
                </div>
              </label>

              <div className="form-note">
                <span>ⓘ</span>
                <p>
                  <strong>Consistent Risk Math:</strong> Maximum Loss Percentage = (Maximum Loss Amount ÷ Investment Amount) × 100.
                  When your portfolio investment amount changes later, your saved loss percentage scales your loss budget consistently.
                </p>
              </div>

              <button className="button button-full" disabled={busy} type="submit">
                {busy
                  ? "Saving & Scoring…"
                  : profile
                  ? "Save Updated Risk Profile"
                  : "Save Risk Profile"}{" "}
                <span>↗</span>
              </button>

              {profile && (
                <button
                  type="button"
                  className="button button-quiet button-full"
                  onClick={() => {
                    hydrateFormFromProfile(profile);
                    setEditing(false);
                    setError("");
                  }}
                >
                  Cancel
                </button>
              )}
            </form>
          </div>
        )}

        {/* Side Column: Interactive Strategy Explorer */}
        <section className="content-card simulator-card">
          <div className="simulator-header">
            <span className="eyebrow">PORTFOLIO EXPLORER</span>
            <h3>Explore Your Investor Style</h3>
            <p className="tiny-muted">
              Adjust the sliders below to see how different time horizons and loss tolerances shape
              your investor classification.
            </p>
          </div>

          <div className="simulator-controls">
            <div className="sim-slider-row">
              <div className="sim-slider-label">
                <span>Your Current Age:</span>
                <strong>{guideAge} years</strong>
              </div>
              <input
                type="range"
                min="21"
                max="70"
                value={guideAge}
                onChange={(e) => setGuideAge(Number(e.target.value))}
              />
              <span className="sim-slider-hint">Younger investors have longer earnings runways</span>
            </div>

            <div className="sim-slider-row">
              <div className="sim-slider-label">
                <span>Investment Horizon:</span>
                <strong>{guideHorizon} years</strong>
              </div>
              <input
                type="range"
                min="1"
                max="30"
                value={guideHorizon}
                onChange={(e) => setGuideHorizon(Number(e.target.value))}
              />
              <span className="sim-slider-hint">Longer horizons absorb market fluctuations better</span>
            </div>

            <div className="sim-slider-row">
              <div className="sim-slider-label">
                <span>Loss Tolerance:</span>
                <strong>{Math.round(guideLossPct * 100)}% of portfolio</strong>
              </div>
              <input
                type="range"
                min="5"
                max="40"
                step="5"
                value={Math.round(guideLossPct * 100)}
                onChange={(e) => setGuideLossPct(Number(e.target.value) / 100)}
              />
              <span className="sim-slider-hint">Your comfort level with temporary market dips</span>
            </div>
          </div>

          <div className="simulator-result-box" style={{ borderColor: guidedResult.color }}>
            <div className="sim-score-circle" style={{ backgroundColor: guidedResult.color }}>
              <span>✓</span>
              <small>Match</small>
            </div>
            <div className="sim-score-info">
              <span className="sim-category" style={{ color: guidedResult.color }}>
                {guidedResult.styleName}
              </span>
              <span className="sim-continuous">{guidedResult.tagline}</span>
            </div>
          </div>

          <div className="asset-allocation-hint">
            <strong>Illustrative Risk Tier Mix:</strong>
            <div className="allocation-bar-visual">
              <div
                className="alloc-segment alloc-equity"
                style={{ width: `${guidedResult.equityPct}%` }}
                title={`Equities & Funds: ${guidedResult.equityPct}%`}
              >
                {guidedResult.equityPct}% Equities
              </div>
              <div
                className="alloc-segment alloc-bonds"
                style={{ width: `${guidedResult.bondsPct}%` }}
                title={`Government Bonds: ${guidedResult.bondsPct}%`}
              >
                {guidedResult.bondsPct}% Bonds
              </div>
              <div
                className="alloc-segment alloc-gold"
                style={{ width: `${guidedResult.goldPct}%` }}
                title={`Gold: ${guidedResult.goldPct}%`}
              >
                {guidedResult.goldPct}% Gold
              </div>
            </div>
            <p>{guidedResult.description}</p>
          </div>
        </section>
      </div>
    </div>
  );
}
