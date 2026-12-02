import { useEffect, useState, useMemo } from "react";
import { Link } from "react-router-dom";
import Notice from "../components/Notice.jsx";
import { holdingsApi } from "../services/api.js";
import { useAuth } from "../context/AuthContext.jsx";

const ASSET_PRESETS = [
  {
    code: "NIFTY_EQUITIES",
    assetClass: "Equities",
    label: "Nifty 50 Equities",
    icon: "📈",
    badgeClass: "badge-stock",
  },
  {
    code: "MUTUAL_FUNDS",
    assetClass: "Mutual Funds",
    label: "Mutual Funds",
    icon: "💼",
    badgeClass: "badge-mf",
  },
  {
    code: "MCX_GOLD",
    assetClass: "Precious Metals",
    label: "Sovereign / MCX Gold",
    icon: "🪙",
    badgeClass: "badge-gold",
  },
  {
    code: "GOVT_10Y_GSEC",
    assetClass: "Sovereign Debt",
    label: "10Y Government Bonds",
    icon: "🏛️",
    badgeClass: "badge-bond",
  },
];

const blankHolding = {
  asset_code: "NIFTY_EQUITIES",
  asset_class: "Equities",
  instrument_name: "",
  quantity: "",
  purchase_value: "",
  current_value: "",
};

function formatMoney(amount) {
  return new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 2,
  }).format(Number(amount || 0));
}

export default function Holdings() {
  const { token } = useAuth();
  const [holdings, setHoldings] = useState([]);
  const [form, setForm] = useState(blankHolding);
  const [editingId, setEditingId] = useState(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  // Filters
  const [filterCode, setFilterCode] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");

  async function loadHoldings() {
    setLoading(true);
    setError("");
    try {
      const data = await holdingsApi.list(token);
      setHoldings(Array.isArray(data) ? data : []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    holdingsApi
      .list(token)
      .then((data) => {
        if (active) setHoldings(Array.isArray(data) ? data : []);
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [token]);

  function handlePresetSelect(code) {
    const preset = ASSET_PRESETS.find((p) => p.code === code);
    setForm((prev) => ({
      ...prev,
      asset_code: code,
      asset_class: preset ? preset.assetClass : prev.asset_class,
    }));
  }

  function startEdit(holding) {
    setEditingId(holding.id);
    setForm({
      asset_code: holding.asset_code || "NIFTY_EQUITIES",
      asset_class: holding.asset_class || "Equities",
      instrument_name: holding.instrument_name || "",
      quantity: holding.quantity ? String(holding.quantity) : "",
      purchase_value: holding.purchase_value !== undefined ? String(holding.purchase_value) : "",
      current_value: holding.current_value !== undefined ? String(holding.current_value) : "",
    });
    setError("");
    setSuccess("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function cancelEdit() {
    setEditingId(null);
    setForm(blankHolding);
    setError("");
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setSuccess("");

    const assetCodeClean = form.asset_code.trim().toUpperCase();
    const assetClassClean = form.asset_class.trim();
    const nameClean = form.instrument_name.trim();
    const qtyNum = Number(form.quantity);
    const purchaseNum = Number(form.purchase_value);
    const currentNum = Number(form.current_value);

    if (!/^[A-Z0-9_]{1,50}$/.test(assetCodeClean)) {
      setError("Asset code must contain only letters, numbers, and underscores.");
      return;
    }
    if (!assetClassClean) {
      setError("Please specify the asset class.");
      return;
    }
    if (!nameClean) {
      setError("Please specify the instrument or asset name.");
      return;
    }
    if (isNaN(qtyNum) || qtyNum <= 0) {
      setError("Quantity must be greater than 0.");
      return;
    }
    if (isNaN(purchaseNum) || purchaseNum < 0) {
      setError("Purchase value cannot be negative.");
      return;
    }
    if (isNaN(currentNum) || currentNum < 0) {
      setError("Current value cannot be negative.");
      return;
    }

    setBusy(true);
    try {
      const payload = {
        asset_code: assetCodeClean,
        asset_class: assetClassClean,
        instrument_name: nameClean,
        quantity: qtyNum.toFixed(6),
        purchase_value: purchaseNum.toFixed(2),
        current_value: currentNum.toFixed(2),
      };

      if (editingId) {
        await holdingsApi.update(token, editingId, payload);
        setSuccess(`Holding "${nameClean}" was successfully updated.`);
      } else {
        await holdingsApi.create(token, payload);
        setSuccess(`Holding "${nameClean}" has been saved.`);
      }
      setForm(blankHolding);
      setEditingId(null);
      await loadHoldings();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleDelete(id, name) {
    if (!window.confirm(`Are you sure you want to remove "${name}" from your recorded holdings?`)) {
      return;
    }
    setError("");
    setSuccess("");
    try {
      await holdingsApi.remove(token, id);
      if (editingId === id) {
        cancelEdit();
      }
      setSuccess(`Holding "${name}" was removed.`);
      await loadHoldings();
    } catch (err) {
      setError(err.message);
    }
  }

  const totalPurchaseValue = useMemo(
    () => holdings.reduce((sum, h) => sum + Number(h.purchase_value || 0), 0),
    [holdings]
  );

  const totalCurrentValue = useMemo(
    () => holdings.reduce((sum, h) => sum + Number(h.current_value || 0), 0),
    [holdings]
  );

  const assetCodesPresent = useMemo(
    () => new Set(holdings.map((h) => h.asset_code)).size,
    [holdings]
  );

  const customAssetCodes = useMemo(() => {
    const presetCodes = new Set(ASSET_PRESETS.map((p) => p.code));
    return [...new Set(holdings.map((h) => h.asset_code).filter((c) => c && !presetCodes.has(c)))].sort();
  }, [holdings]);

  const filteredHoldings = useMemo(() => {
    return holdings.filter((item) => {
      const matchesCode = filterCode === "all" || item.asset_code === filterCode;
      const q = searchQuery.toLowerCase().trim();
      const matchesSearch =
        !q ||
        (item.instrument_name && item.instrument_name.toLowerCase().includes(q)) ||
        (item.asset_code && item.asset_code.toLowerCase().includes(q)) ||
        (item.asset_class && item.asset_class.toLowerCase().includes(q));
      return matchesCode && matchesSearch;
    });
  }, [holdings, filterCode, searchQuery]);

  const gainLoss = totalCurrentValue - totalPurchaseValue;

  return (
    <div className="section-wrap inner-page holdings-page">
      <div className="page-heading">
        <span className="eyebrow">PORTFOLIO INVENTORY</span>
        <h1>
          Your recorded <em>holdings.</em>
        </h1>
        <p>
          Track your active investments across Nifty 50 equities, mutual funds, gold, and government bonds.
          Your holdings form the real-world baseline compared against ML-optimized allocations.
        </p>
      </div>

      <Notice type="error" onClose={() => setError("")}>
        {error}
      </Notice>
      <Notice type="success" onClose={() => setSuccess("")}>
        {success}
      </Notice>

      {/* Summary KPI Cards */}
      <div className="stats-grid holdings-stats-grid">
        <article className="stat-card stat-primary">
          <span className="stat-label">CURRENT VALUE</span>
          <strong>{formatMoney(totalCurrentValue)}</strong>
          <span className="stat-caption">
            Invested: {formatMoney(totalPurchaseValue)} ({gainLoss >= 0 ? "+" : ""}
            {formatMoney(gainLoss)})
          </span>
          <span className="stat-watermark">₹</span>
        </article>

        <article className="stat-card">
          <span className="stat-label">TOTAL HOLDINGS</span>
          <strong>{holdings.length}</strong>
          <span className="stat-caption">Individual instruments tracked</span>
          <span className="stat-watermark">◎</span>
        </article>

        <article className="stat-card">
          <span className="stat-label">ASSET CATEGORIES</span>
          <strong>{assetCodesPresent}</strong>
          <span className="stat-caption">Distinct asset codes held</span>
          <span className="stat-watermark">⌁</span>
        </article>

        <article className="stat-card">
          <span className="stat-label">COMPARE &amp; OPTIMIZE</span>
          <strong className="stat-word">Ready</strong>
          <span className="stat-caption">
            <Link to="/portfolio" className="small-text-link">
              Launch ML Optimizer →
            </Link>
          </span>
          <span className="stat-watermark">↗</span>
        </article>
      </div>

      <div className="goals-layout holdings-layout">
        {/* Left Column: Add / Edit Holding Form */}
        <div className="content-card goal-form-card">
          <span className="eyebrow">{editingId ? "UPDATE ASSET" : "RECORD ASSET"}</span>
          <h2>{editingId ? "Edit Holding" : "Add New Holding"}</h2>
          <p className="muted">
            {editingId
              ? "Modify the asset code, quantity, purchase value, or current value."
              : "Enter details of any stock, fund, gold, or bond holding you own."}
          </p>

          <form className="form-stack" onSubmit={handleSubmit}>
            <label>
              Asset Category (Optimizer Bucket)
              <div className="select-wrap">
                <select
                  value={ASSET_PRESETS.some((p) => p.code === form.asset_code) ? form.asset_code : "CUSTOM"}
                  onChange={(e) => {
                    if (e.target.value !== "CUSTOM") {
                      handlePresetSelect(e.target.value);
                    }
                  }}
                >
                  {ASSET_PRESETS.map((p) => (
                    <option key={p.code} value={p.code}>
                      {p.icon} {p.label} ({p.code})
                    </option>
                  ))}
                  <option value="CUSTOM">Other / Custom Asset Code</option>
                </select>
              </div>
            </label>

            <label>
              Asset Code
              <input
                type="text"
                placeholder="e.g. NIFTY_EQUITIES or RELIANCE"
                value={form.asset_code}
                onChange={(e) => setForm({ ...form, asset_code: e.target.value.toUpperCase() })}
                required
                maxLength={50}
              />
            </label>

            <label>
              Asset Class
              <input
                type="text"
                placeholder="e.g. Equities, Mutual Funds, Precious Metals"
                value={form.asset_class}
                onChange={(e) => setForm({ ...form, asset_class: e.target.value })}
                required
                maxLength={100}
              />
            </label>

            <label>
              Instrument / Asset Name
              <input
                type="text"
                placeholder="e.g. Nifty 50 ETF, HDFC Flexi Cap, SGB 2028"
                value={form.instrument_name}
                onChange={(e) => setForm({ ...form, instrument_name: e.target.value })}
                required
                maxLength={150}
              />
            </label>

            <label>
              Units / Quantity
              <input
                type="number"
                step="any"
                min="0.000001"
                placeholder="e.g. 10 or 4.5"
                value={form.quantity}
                onChange={(e) => setForm({ ...form, quantity: e.target.value })}
                required
              />
            </label>

            <label>
              Purchase Value (Total Cost)
              <div className="input-with-prefix">
                <span>₹</span>
                <input
                  type="number"
                  step="0.01"
                  min="0"
                  placeholder="e.g. 50000"
                  value={form.purchase_value}
                  onChange={(e) => setForm({ ...form, purchase_value: e.target.value })}
                  required
                />
              </div>
            </label>

            <label>
              Current Market Value
              <div className="input-with-prefix">
                <span>₹</span>
                <input
                  type="number"
                  step="0.01"
                  min="0"
                  placeholder="e.g. 54500"
                  value={form.current_value}
                  onChange={(e) => setForm({ ...form, current_value: e.target.value })}
                  required
                />
              </div>
            </label>

            <div className="form-actions-row">
              <button className="button button-full" type="submit" disabled={busy}>
                {busy
                  ? "Saving…"
                  : editingId
                  ? "Update Holding"
                  : "+ Record Holding"}{" "}
                <span>↗</span>
              </button>
              {editingId && (
                <button
                  type="button"
                  className="button button-quiet button-full"
                  onClick={cancelEdit}
                >
                  Cancel Edit
                </button>
              )}
            </div>
          </form>
        </div>

        {/* Right Column: Holdings List and Filters */}
        <section className="goal-list-section">
          <div className="goals-controls-card content-card">
            <div className="filter-controls-row">
              <div className="search-box">
                <span className="search-icon">🔍</span>
                <input
                  type="text"
                  placeholder="Filter by instrument, code, or class…"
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

              <div className="filter-pills-row">
                <button
                  type="button"
                  className={`filter-pill ${filterCode === "all" ? "filter-pill-active" : ""}`}
                  onClick={() => setFilterCode("all")}
                >
                  All ({holdings.length})
                </button>
                {ASSET_PRESETS.map((p) => {
                  const count = holdings.filter((h) => h.asset_code === p.code).length;
                  return (
                    <button
                      type="button"
                      key={p.code}
                      className={`filter-pill ${filterCode === p.code ? "filter-pill-active" : ""}`}
                      onClick={() => setFilterCode(p.code)}
                    >
                      {p.icon} {p.label} ({count})
                    </button>
                  );
                })}
                {customAssetCodes.map((code) => {
                  const count = holdings.filter((h) => h.asset_code === code).length;
                  return (
                    <button
                      type="button"
                      key={code}
                      className={`filter-pill ${filterCode === code ? "filter-pill-active" : ""}`}
                      onClick={() => setFilterCode(code)}
                    >
                      • {code} ({count})
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {loading ? (
            <div className="loading-card">
              <span className="spinner" /> Loading your holdings inventory…
            </div>
          ) : filteredHoldings.length > 0 ? (
            <div className="holdings-table-wrap">
              <table className="holdings-table">
                <thead>
                  <tr>
                    <th>Instrument</th>
                    <th>Asset Code</th>
                    <th>Quantity</th>
                    <th>Purchase Value</th>
                    <th>Current Value</th>
                    <th>Gain / Loss</th>
                    <th style={{ textAlign: "right" }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredHoldings.map((h) => {
                    const preset = ASSET_PRESETS.find((p) => p.code === h.asset_code) || {
                      icon: "•",
                      badgeClass: "badge-default",
                    };
                    const qtyVal = Number(h.quantity || 0);
                    const purchaseVal = Number(h.purchase_value || 0);
                    const currentVal = Number(h.current_value || 0);
                    const pnlVal = currentVal - purchaseVal;
                    const pnlPct = purchaseVal > 0 ? (pnlVal / purchaseVal) * 100 : null;

                    return (
                      <tr key={h.id} className={editingId === h.id ? "row-highlight" : ""}>
                        <td>
                          <div className="holding-name-cell">
                            <span className="holding-icon">{preset.icon}</span>
                            <div className="asset-name-stack">
                              <strong>{h.instrument_name}</strong>
                              <span className="tiny-muted">{h.asset_class}</span>
                            </div>
                          </div>
                        </td>
                        <td>
                          <span className={`asset-badge ${preset.badgeClass}`}>
                            {h.asset_code}
                          </span>
                        </td>
                        <td>
                          <strong>{qtyVal.toLocaleString("en-IN", { maximumFractionDigits: 4 })}</strong>
                        </td>
                        <td>
                          <span className="tiny-muted">{formatMoney(purchaseVal)}</span>
                        </td>
                        <td>
                          <strong className="holding-val-text">{formatMoney(currentVal)}</strong>
                        </td>
                        <td>
                          <div className={pnlVal >= 0 ? "pnl-positive" : "pnl-negative"}>
                            <strong>
                              {pnlVal >= 0 ? "+" : ""}
                              {formatMoney(pnlVal)}
                            </strong>
                            {pnlPct !== null && (
                              <small className="pnl-pct">
                                {pnlPct >= 0 ? "+" : ""}
                                {pnlPct.toFixed(2)}%
                              </small>
                            )}
                          </div>
                        </td>
                        <td style={{ textAlign: "right" }}>
                          <div className="action-btns-cell">
                            <button
                              type="button"
                              className="edit-goal-btn"
                              title="Edit this holding"
                              onClick={() => startEdit(h)}
                            >
                              ✎
                            </button>
                            <button
                              type="button"
                              className="delete-goal-btn"
                              title="Delete this holding"
                              onClick={() => handleDelete(h.id, h.instrument_name)}
                            >
                              ✕
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty-state">
              <span className="empty-icon">📊</span>
              <h3>No holdings found</h3>
              <p>
                {searchQuery || filterCode !== "all"
                  ? "No holdings matched your filter criteria."
                  : "You haven't recorded any holdings yet. Add your current mutual funds, stocks, gold, or bonds using the form."}
              </p>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
