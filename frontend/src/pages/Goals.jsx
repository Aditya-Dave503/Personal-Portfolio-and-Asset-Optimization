import { useEffect, useState, useMemo } from "react";
import { Link } from "react-router-dom";
import Notice from "../components/Notice.jsx";
import { analyticsApi, goalsApi, portfoliosApi } from "../services/api.js";
import { useAuth } from "../context/AuthContext.jsx";

const CATEGORIES = [
  { value: "retirement", label: "Retirement", icon: "◷", desc: "Long-term nest egg" },
  { value: "house_down_payment", label: "Home Down Payment", icon: "⌂", desc: "Property acquisition" },
  { value: "higher_education", label: "Higher Education", icon: "🎓", desc: "Tuition & academic funding" },
  { value: "other", label: "Other Milestone", icon: "↗", desc: "Personal life goal" },
];

const blankForm = {
  name: "",
  category: "retirement",
  target_amount: "",
  target_date: "",
};

function formatMoney(amount) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(Number(amount || 0));
}

function getCountdown(targetDateStr) {
  if (!targetDateStr) return { text: "", isUrgent: false };
  const now = new Date();
  const todayMidnight = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const target = new Date(`${targetDateStr}T00:00:00`);
  const diffMs = target.getTime() - todayMidnight.getTime();
  const diffDays = Math.round(diffMs / (1000 * 60 * 60 * 24));

  if (diffDays < 0) return { text: "Target date passed", isUrgent: true };
  if (diffDays === 0) return { text: "Due today", isUrgent: true };
  if (diffDays <= 90) return { text: `${diffDays} days left`, isUrgent: true };

  const months = Math.floor(diffDays / 30.4375);
  const years = Math.floor(months / 12);
  const remMonths = months % 12;

  if (years > 0 && remMonths > 0) {
    return { text: `${years}y ${remMonths}m runway`, isUrgent: false };
  }
  if (years > 0) {
    return { text: `${years} year${years === 1 ? "" : "s"} runway`, isUrgent: false };
  }
  return { text: `${months} month${months === 1 ? "" : "s"} runway`, isUrgent: false };
}

function getRunwayYears(targetDateStr) {
  if (!targetDateStr) return 5;
  const now = new Date();
  const target = new Date(`${targetDateStr}T00:00:00`);
  const diffDays = Math.ceil((target.getTime() - now.getTime()) / (1000 * 60 * 60 * 24));
  return Math.max(1, Math.round(diffDays / 365.25));
}

function formatCompactMoney(amount) {
  const num = Number(amount || 0);
  if (num >= 1e7) return `₹${(num / 1e7).toFixed(2)} Cr`;
  if (num >= 1e5) return `₹${(num / 1e5).toFixed(2)} L`;
  return formatMoney(num);
}

function GoalTrajectoryChart({ trajectories, timeGrid, targetAmount }) {
  if (!Array.isArray(trajectories) || trajectories.length === 0 || !Array.isArray(timeGrid) || timeGrid.length < 2) {
    return null;
  }

  const width = 560;
  const height = 220;
  const padL = 56;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const allVals = trajectories.flatMap((t) => t.values || []);
  const maxVal = Math.max(Number(targetAmount || 0) * 1.1, ...allVals, 1);
  const maxX = Math.max(timeGrid[timeGrid.length - 1] || 1, 1);

  const toX = (yr) => padL + (yr / maxX) * innerW;
  const toY = (val) => padT + innerH - (Math.max(0, val) / maxVal) * innerH;
  const targetY = toY(Number(targetAmount || 0));

  return (
    <div className="goal-sim-chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Monte Carlo goal wealth trajectories">
        {[0.25, 0.5, 0.75, 1].map((frac) => {
          const val = maxVal * frac;
          const y = toY(val);
          return (
            <g key={frac}>
              <line x1={padL} x2={width - padR} y1={y} y2={y} stroke="#e7ece4" strokeDasharray="3 4" />
              <text x={padL - 6} y={y + 3} textAnchor="end" fontSize="9" fill="#7d8a7e">
                {formatCompactMoney(val)}
              </text>
            </g>
          );
        })}

        {trajectories.map((path, idx) => {
          const d = (path.values || [])
            .map((v, i) => `${i === 0 ? "M" : "L"}${toX(timeGrid[i] ?? 0).toFixed(1)},${toY(v).toFixed(1)}`)
            .join(" ");
          return (
            <path
              key={path.path_id ?? idx}
              d={d}
              fill="none"
              stroke={idx % 2 === 0 ? "#315f45" : "#6c9a78"}
              strokeOpacity="0.45"
              strokeWidth="1.7"
            />
          );
        })}

        <line
          x1={padL}
          x2={width - padR}
          y1={targetY}
          y2={targetY}
          stroke="#b65a2b"
          strokeWidth="2"
          strokeDasharray="6 4"
        />
        <text x={width - padR} y={Math.max(padT + 10, targetY - 5)} textAnchor="end" fontSize="9" fontWeight="700" fill="#b65a2b">
          Target {formatCompactMoney(targetAmount)}
        </text>

        <text x={padL} y={height - 6} fontSize="9" fill="#7d8a7e">0y</text>
        <text x={padL + innerW / 2} y={height - 6} textAnchor="middle" fontSize="9" fill="#7d8a7e">
          {(maxX / 2).toFixed(1)}y
        </text>
        <text x={width - padR} y={height - 6} textAnchor="end" fontSize="9" fill="#7d8a7e">
          {maxX.toFixed(1)}y
        </text>
      </svg>
    </div>
  );
}

export default function Goals() {
  const { token } = useAuth();
  const [goals, setGoals] = useState([]);
  const [form, setForm] = useState(blankForm);
  const [editingId, setEditingId] = useState(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  // Filters and sorting
  const [selectedCategory, setSelectedCategory] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [sortBy, setSortBy] = useState("date_asc");

  // Monte Carlo Goal Simulator state
  const [latestPortfolio, setLatestPortfolio] = useState(null);
  const [simGoal, setSimGoal] = useState(null);
  const [simForm, setSimForm] = useState({
    initial_capital: "100000",
    monthly_sip: "10000",
    horizon_years: "5",
    expected_annual_return_pct: "11.5",
    annual_volatility_pct: "14.0",
    cpi_inflation_rate_pct: "5.5",
  });
  const [simBusy, setSimBusy] = useState(false);
  const [simError, setSimError] = useState("");
  const [simResult, setSimResult] = useState(null);

  const todayStr = useMemo(() => {
    const d = new Date();
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
  }, []);

  async function loadGoals() {
    try {
      const result = await goalsApi.list(token);
      setGoals(Array.isArray(result) ? result : []);
    } catch (e) {
      setError(e.message);
    }
  }

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([
      goalsApi.list(token),
      portfoliosApi.list(token).catch(() => []),
    ])
      .then(([result, ports]) => {
        if (active) {
          setGoals(Array.isArray(result) ? result : []);
          if (Array.isArray(ports) && ports.length > 0) {
            setLatestPortfolio(ports[0]);
          }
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

  function startEdit(goal) {
    setEditingId(goal.id);
    setForm({
      name: goal.name,
      category: goal.category,
      target_amount: String(goal.target_amount),
      target_date: goal.target_date,
    });
    setError("");
    setSuccess("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function resetForm() {
    setEditingId(null);
    setForm(blankForm);
    setError("");
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
    setSuccess("");
    setBusy(true);

    const payload = {
      name: form.name.trim(),
      category: form.category,
      target_amount: String(form.target_amount),
      target_date: form.target_date,
    };

    if (payload.target_date < todayStr) {
      setError("Target date cannot be in the past.");
      setBusy(false);
      return;
    }

    try {
      if (editingId !== null) {
        await goalsApi.update(token, editingId, payload);
        setSuccess(`Goal "${payload.name}" updated successfully.`);
      } else {
        await goalsApi.create(token, payload);
        setSuccess(`Goal "${payload.name}" added to your plan.`);
      }
      resetForm();
      await loadGoals();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function removeGoal(goal) {
    if (!window.confirm(`Are you sure you want to delete "${goal.name}"?`)) {
      return;
    }
    setError("");
    setSuccess("");
    try {
      await goalsApi.remove(token, goal.id);
      if (editingId === goal.id) resetForm();
      await loadGoals();
      setSuccess(`Goal "${goal.name}" removed.`);
    } catch (e) {
      setError(e.message);
    }
  }

  function openSimulator(goal) {
    const runway = getRunwayYears(goal.target_date);
    const defaultRet =
      latestPortfolio?.expected_annual_return_pct != null
        ? Number(latestPortfolio.expected_annual_return_pct).toFixed(2)
        : "11.5";
    const defaultVol =
      latestPortfolio?.expected_annual_volatility_pct != null
        ? Number(latestPortfolio.expected_annual_volatility_pct).toFixed(2)
        : "14.0";

    setSimGoal(goal);
    setSimResult(null);
    setSimError("");
    setSimForm({
      initial_capital: "100000",
      monthly_sip: "10000",
      horizon_years: String(runway),
      expected_annual_return_pct: defaultRet,
      annual_volatility_pct: defaultVol,
      cpi_inflation_rate_pct: "5.5",
    });
  }

  async function runGoalSimulation(e) {
    e.preventDefault();
    if (!simGoal) return;
    setSimBusy(true);
    setSimError("");
    try {
      const data = await analyticsApi.simulateGoal(token, {
        target_amount: Number(simGoal.target_amount),
        initial_capital: Number(simForm.initial_capital || 0),
        monthly_sip: Number(simForm.monthly_sip || 0),
        horizon_years: Number(simForm.horizon_years || 1),
        expected_annual_return_pct: Number(simForm.expected_annual_return_pct || 11.5),
        annual_volatility_pct: Number(simForm.annual_volatility_pct || 14.0),
        cpi_inflation_rate_pct: Number(simForm.cpi_inflation_rate_pct || 5.5),
      });
      setSimResult(data);
    } catch (err) {
      if (err.status === 404) {
        setSimError("Goal simulation endpoint is not available on the connected API yet.");
      } else {
        setSimError(err.message);
      }
    } finally {
      setSimBusy(false);
    }
  }

  // Filtered and sorted goals list
  const filteredGoals = useMemo(() => {
    let list = [...goals];

    if (selectedCategory !== "all") {
      list = list.filter((g) => g.category === selectedCategory);
    }

    if (searchQuery.trim()) {
      const q = searchQuery.toLowerCase().trim();
      list = list.filter((g) => g.name.toLowerCase().includes(q));
    }

    list.sort((a, b) => {
      if (sortBy === "date_asc") return new Date(a.target_date) - new Date(b.target_date);
      if (sortBy === "date_desc") return new Date(b.target_date) - new Date(a.target_date);
      if (sortBy === "amount_desc") return Number(b.target_amount) - Number(a.target_amount);
      if (sortBy === "amount_asc") return Number(a.target_amount) - Number(b.target_amount);
      if (sortBy === "name_asc") return a.name.localeCompare(b.name);
      return 0;
    });

    return list;
  }, [goals, selectedCategory, searchQuery, sortBy]);

  const totalAllTarget = goals.reduce((s, g) => s + Number(g.target_amount || 0), 0);
  const totalFilteredTarget = filteredGoals.reduce((s, g) => s + Number(g.target_amount || 0), 0);

  return (
    <div className="section-wrap inner-page goals-page">
      <div className="page-heading goals-heading">
        <div>
          <span className="eyebrow">SAVINGS &amp; INVESTMENT TARGETS</span>
          <h1>
            Financial <em>goals.</em>
          </h1>
          <p>
            Give the milestones that matter a name, a target amount, and a target date.
            Organize your future one milestone at a time.
          </p>
        </div>
        <div className="goal-total">
          <span>TOTAL PLANNED TARGET</span>
          <strong>{formatMoney(totalAllTarget)}</strong>
          <small>
            Across {goals.length} active milestone{goals.length === 1 ? "" : "s"}
          </small>
        </div>
      </div>

      <Notice type="error" onClose={() => setError("")}>
        {error}
      </Notice>
      <Notice type="success" onClose={() => setSuccess("")}>
        {success}
      </Notice>

      <div className="goals-layout">
        {/* Left Form Card */}
        <section className={`content-card goal-form-card ${editingId !== null ? "form-editing-mode" : ""}`}>
          <div className="form-card-header">
            <span className="eyebrow">
              {editingId !== null ? "UPDATE MILESTONE" : "NEW MILESTONE"}
            </span>
            {editingId !== null && <span className="editing-indicator-badge">Editing Mode</span>}
          </div>
          <h2>{editingId !== null ? "Edit your goal" : "Add a financial goal"}</h2>
          <p className="muted">
            {editingId !== null
              ? "Update the details of your milestone below and save changes."
              : "Set a clear financial milestone to guide your savings and portfolio allocation."}
          </p>

          <form className="form-stack" onSubmit={submit}>
            <label>
              Goal Name
              <span className="label-help">Give your goal a descriptive name</span>
              <input
                value={form.name}
                maxLength={100}
                onChange={(e) => setForm({ ...form, name: e.target.value })}
                placeholder="e.g. Dream Home Downpayment"
                required
              />
            </label>

            <label>
              Category
              <div className="select-wrap">
                <select
                  value={form.category}
                  onChange={(e) => setForm({ ...form, category: e.target.value })}
                  required
                >
                  {CATEGORIES.map((c) => (
                    <option value={c.value} key={c.value}>
                      {c.label} ({c.desc})
                    </option>
                  ))}
                </select>
              </div>
            </label>

            <label>
              Target Amount
              <span className="label-help">How much do you need to reach this goal?</span>
              <div className="input-with-prefix">
                <span>₹</span>
                <input
                  type="number"
                  min="0.01"
                  step="0.01"
                  max="9999999999.99"
                  value={form.target_amount}
                  onChange={(e) => setForm({ ...form, target_amount: e.target.value })}
                  placeholder="e.g. 2500000"
                  required
                />
              </div>
            </label>

            <label>
              Target Date
              <span className="label-help">When do you want to accomplish this goal?</span>
              <input
                type="date"
                min={todayStr}
                value={form.target_date}
                onChange={(e) => setForm({ ...form, target_date: e.target.value })}
                required
              />
            </label>

            <button className="button button-full" disabled={busy} type="submit">
              {busy ? "Saving…" : editingId !== null ? "Save Changes" : "Add Goal"} <span>↗</span>
            </button>

            {editingId !== null && (
              <button type="button" className="button button-quiet button-full" onClick={resetForm}>
                Cancel Editing
              </button>
            )}
          </form>
        </section>

        {/* Right Goals List Section */}
        <section className="goal-list-section">
          {/* Controls: Search, Category Filter, and Sort */}
          <div className="goals-controls-card content-card">
            <div className="filter-pills-row">
              <button
                type="button"
                className={`filter-pill ${selectedCategory === "all" ? "filter-pill-active" : ""}`}
                onClick={() => setSelectedCategory("all")}
              >
                All Goals ({goals.length})
              </button>
              {CATEGORIES.map((c) => {
                const count = goals.filter((g) => g.category === c.value).length;
                return (
                  <button
                    key={c.value}
                    type="button"
                    className={`filter-pill ${selectedCategory === c.value ? "filter-pill-active" : ""}`}
                    onClick={() => setSelectedCategory(c.value)}
                  >
                    {c.icon} {c.label} ({count})
                  </button>
                );
              })}
            </div>

            <div className="search-and-sort-row">
              <div className="search-box">
                <span className="search-icon">🔍</span>
                <input
                  type="text"
                  placeholder="Search goals by name..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                />
                {searchQuery && (
                  <button
                    type="button"
                    className="clear-search-btn"
                    onClick={() => setSearchQuery("")}
                    title="Clear search"
                  >
                    ×
                  </button>
                )}
              </div>

              <div className="sort-box">
                <label htmlFor="goal-sort-select">Sort by:</label>
                <select
                  id="goal-sort-select"
                  value={sortBy}
                  onChange={(e) => setSortBy(e.target.value)}
                >
                  <option value="date_asc">Target Date (Soonest first)</option>
                  <option value="date_desc">Target Date (Farthest first)</option>
                  <option value="amount_desc">Target Amount (High to Low)</option>
                  <option value="amount_asc">Target Amount (Low to High)</option>
                  <option value="name_asc">Name (A-Z)</option>
                </select>
              </div>
            </div>

            {(selectedCategory !== "all" || searchQuery) && (
              <div className="filter-summary-row">
                <span>
                  Showing <strong>{filteredGoals.length}</strong> of <strong>{goals.length}</strong> goals
                  {selectedCategory !== "all" && ` in ${CATEGORIES.find((c) => c.value === selectedCategory)?.label}`}
                  {searchQuery && ` matching "${searchQuery}"`} (Subtotal: {formatMoney(totalFilteredTarget)})
                </span>
                <button
                  type="button"
                  className="reset-filters-btn"
                  onClick={() => {
                    setSelectedCategory("all");
                    setSearchQuery("");
                  }}
                >
                  Reset filters
                </button>
              </div>
            )}
          </div>

          {/* Goal List Display */}
          {loading ? (
            <div className="loading-card content-card">
              <span className="spinner" /> Loading your goals…
            </div>
          ) : filteredGoals.length === 0 ? (
            <div className="empty-state content-card">
              <span className="empty-icon">◎</span>
              <h3>No goals found</h3>
              <p>
                {goals.length === 0
                  ? "You haven't added any goals yet. Use the form on the left to create your first milestone."
                  : "No goals match your search or category filter."}
              </p>
              {goals.length > 0 && (
                <button
                  type="button"
                  className="button button-small button-quiet"
                  onClick={() => {
                    setSelectedCategory("all");
                    setSearchQuery("");
                  }}
                >
                  Show all goals
                </button>
              )}
            </div>
          ) : (
            <div className="goal-list">
              {filteredGoals.map((goal) => {
                const countdown = getCountdown(goal.target_date);
                const categoryObj = CATEGORIES.find((c) => c.value === goal.category);
                const isEditing = editingId === goal.id;

                return (
                  <article
                    className={`goal-item content-card ${isEditing ? "goal-card-active" : ""}`}
                    key={goal.id}
                  >
                    <div className="goal-item-top">
                      <span className={`goal-avatar goal-avatar-${goal.category}`}>
                        {categoryObj?.icon || "↗"}
                      </span>
                      <span className="category-label">
                        {categoryObj?.label || goal.category}
                      </span>
                      <div className="goal-menu">
                        <button
                          type="button"
                          className="edit-goal-btn"
                          aria-label={`Edit ${goal.name}`}
                          onClick={() => startEdit(goal)}
                          title="Edit goal"
                        >
                          ✎
                        </button>
                        <button
                          type="button"
                          className="delete-goal-btn"
                          aria-label={`Delete ${goal.name}`}
                          onClick={() => removeGoal(goal)}
                          title="Delete goal"
                        >
                          ×
                        </button>
                      </div>
                    </div>

                    <h3 title={goal.name}>{goal.name}</h3>
                    <strong className="goal-item-amount">{formatMoney(goal.target_amount)}</strong>

                    <div className="goal-item-foot">
                      <div className="target-date-box">
                        <span className="target-label">Target Date</span>
                        <time dateTime={goal.target_date}>
                          {new Date(`${goal.target_date}T00:00:00`).toLocaleDateString("en-IN", {
                            day: "numeric",
                            month: "short",
                            year: "numeric",
                          })}
                        </time>
                      </div>
                      <span className={`countdown-badge ${countdown.isUrgent ? "countdown-urgent" : ""}`}>
                        {countdown.text}
                      </span>
                    </div>

                    <div className="goal-action-row goal-card-actions">
                      <button
                        type="button"
                        className="button button-small button-quiet"
                        onClick={() => openSimulator(goal)}
                        title="Run Monte Carlo & inflation simulation for this goal"
                      >
                        Simulate ✦
                      </button>
                      <Link
                        to={`/portfolio?amount=${goal.target_amount}&goalName=${encodeURIComponent(
                          goal.name
                        )}&horizon=${getRunwayYears(goal.target_date)}`}
                        className="button button-small button-quiet"
                        title="Run ML optimizer targeting this goal amount"
                      >
                        Optimize ↗
                      </Link>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {simGoal && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          aria-labelledby="goal-sim-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) setSimGoal(null);
          }}
        >
          <div className="modal-card content-card">
            <div className="card-heading">
              <div>
                <span className="eyebrow">MONTE CARLO &amp; INFLATION SIMULATOR</span>
                <h2 id="goal-sim-title">{simGoal.name}</h2>
                <p className="tiny-muted">
                  Target: <strong>{formatMoney(simGoal.target_amount)}</strong> · Target Date:{" "}
                  {simGoal.target_date}
                </p>
              </div>
              <button
                type="button"
                className="notice-close"
                aria-label="Close simulator"
                onClick={() => setSimGoal(null)}
              >
                ×
              </button>
            </div>

            <Notice type="error" onClose={() => setSimError("")}>
              {simError}
            </Notice>

            <form className="sim-modal-form" onSubmit={runGoalSimulation}>
              <label>
                Initial Capital (₹)
                <input
                  type="number"
                  min="0"
                  step="100"
                  value={simForm.initial_capital}
                  onChange={(e) => setSimForm({ ...simForm, initial_capital: e.target.value })}
                  required
                />
              </label>
              <label>
                Monthly SIP (₹)
                <input
                  type="number"
                  min="0"
                  step="100"
                  value={simForm.monthly_sip}
                  onChange={(e) => setSimForm({ ...simForm, monthly_sip: e.target.value })}
                  required
                />
              </label>
              <label>
                Horizon (Years)
                <input
                  type="number"
                  min="1"
                  max="50"
                  step="1"
                  value={simForm.horizon_years}
                  onChange={(e) => setSimForm({ ...simForm, horizon_years: e.target.value })}
                  required
                />
              </label>
              <label>
                Expected Return (% p.a.)
                <input
                  type="number"
                  step="0.01"
                  min="-20"
                  max="40"
                  value={simForm.expected_annual_return_pct}
                  onChange={(e) =>
                    setSimForm({ ...simForm, expected_annual_return_pct: e.target.value })
                  }
                  required
                />
              </label>
              <label>
                Volatility (% p.a.)
                <input
                  type="number"
                  step="0.01"
                  min="0"
                  max="60"
                  value={simForm.annual_volatility_pct}
                  onChange={(e) =>
                    setSimForm({ ...simForm, annual_volatility_pct: e.target.value })
                  }
                  required
                />
              </label>
              <label>
                CPI Inflation (% p.a.)
                <input
                  type="number"
                  step="0.01"
                  min="0"
                  max="20"
                  value={simForm.cpi_inflation_rate_pct}
                  onChange={(e) =>
                    setSimForm({ ...simForm, cpi_inflation_rate_pct: e.target.value })
                  }
                  required
                />
              </label>
              <div className="sim-modal-submit">
                <button className="button button-small" type="submit" disabled={simBusy}>
                  {simBusy ? "Simulating 1,000 paths…" : "Run Monte Carlo Simulation"} <span>↗</span>
                </button>
              </div>
            </form>

            {simResult?.simulation && (
              <div className="sim-results-panel">
                <div className="sim-kpi-grid">
                  <div className="metric-box">
                    <span className="metric-label">PROBABILITY OF SUCCESS</span>
                    <strong
                      className={
                        simResult.simulation.probability_of_success_pct >= 75
                          ? "metric-primary"
                          : simResult.simulation.probability_of_success_pct >= 45
                          ? "metric-highlight"
                          : "pnl-neg-val"
                      }
                    >
                      {Number(simResult.simulation.probability_of_success_pct).toFixed(1)}%
                    </strong>
                    <span className="metric-sub">
                      {simResult.simulation.n_simulations} stochastic paths
                    </span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-label">MEDIAN WEALTH (P50)</span>
                    <strong>{formatCompactMoney(simResult.simulation.percentile_50_wealth)}</strong>
                    <span className="metric-sub">
                      Invested: {formatCompactMoney(simResult.simulation.total_invested_capital)}
                    </span>
                  </div>
                  <div className="metric-box">
                    <span className="metric-label">BEAR (P10) / BULL (P90)</span>
                    <strong style={{ fontSize: "15px" }}>
                      {formatCompactMoney(simResult.simulation.percentile_10_wealth)} /{" "}
                      {formatCompactMoney(simResult.simulation.percentile_90_wealth)}
                    </strong>
                    <span className="metric-sub">10th–90th percentile spread</span>
                  </div>
                </div>

                <GoalTrajectoryChart
                  trajectories={simResult.simulation.sample_trajectories}
                  timeGrid={simResult.simulation.time_grid_years}
                  targetAmount={simResult.simulation.target_amount}
                />

                {simResult.inflation && (
                  <div className="inflation-callout">
                    <strong>
                      Fisher Inflation Reality Check ({simResult.inflation.annual_inflation_rate_pct}% CPI):
                    </strong>{" "}
                    Real annual return is{" "}
                    <strong>{Number(simResult.inflation.annual_real_return_pct).toFixed(2)}% p.a.</strong>{" "}
                    Projected nominal wealth of{" "}
                    <strong>{formatMoney(simResult.inflation.nominal_future_wealth)}</strong> equals{" "}
                    <strong>{formatMoney(simResult.inflation.real_purchasing_power_today)}</strong> in
                    today&apos;s purchasing power (inflation drag:{" "}
                    {formatMoney(simResult.inflation.inflation_drag_rupees)}).
                    {simResult.inflation.inflation_adjusted_target_inr && (
                      <>
                        {" "}
                        Equivalent inflation-adjusted goal target:{" "}
                        <strong>{formatMoney(simResult.inflation.inflation_adjusted_target_inr)}</strong>.
                      </>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
