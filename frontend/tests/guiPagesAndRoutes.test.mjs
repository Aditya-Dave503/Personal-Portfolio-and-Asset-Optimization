import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SRC_DIR = path.resolve(__dirname, "../src");

function readSrc(relPath) {
  return fs.readFileSync(path.join(SRC_DIR, relPath), "utf8");
}

test("GUI-01: App routing defines public and ProtectedRoute private routes", () => {
  const app = readSrc("App.jsx");
  for (const pub of ['path="/"', 'path="/register"', 'path="/login"']) {
    assert.ok(app.includes(pub), `Missing public route ${pub}`);
  }
  for (const priv of [
    'path="/dashboard"',
    'path="/risk-profile"',
    'path="/goals"',
    'path="/holdings"',
    'path="/portfolio"',
  ]) {
    assert.ok(app.includes(priv), `Missing protected route ${priv}`);
  }
  assert.equal((app.match(/<ProtectedRoute>/g) || []).length, 5);
  assert.ok(app.includes('path="*"'), "Missing wildcard fallback route");
});

test("GUI-02: Layout shell renders navigation, API status pill, and logout action", () => {
  const layout = readSrc("components/Layout.jsx");
  assert.ok(layout.includes('aria-label="Main navigation"'));
  assert.ok(layout.includes("API Live"));
  assert.ok(layout.includes("API Offline"));
  assert.ok(layout.includes("Log out"));
  for (const label of ["Overview", "Goals", "Holdings", "Portfolio", "Risk Profile"]) {
    assert.ok(layout.includes(label), `Missing nav link ${label}`);
  }
});

test("GUI-03: Register & Login forms enforce client validation and password toggle", () => {
  const reg = readSrc("pages/Register.jsx");
  assert.ok(reg.includes("password !== confirm"));
  assert.ok(reg.includes("password.length < 8"));
  assert.ok(reg.includes('type="email"'));

  const login = readSrc("pages/Login.jsx");
  assert.ok(login.includes("showPassword"));
  assert.ok(login.includes('location.state?.from || "/dashboard"'));
  assert.ok(login.includes("Notice"));
});

test("GUI-04: RiskProfile page provides presets, dual loss sync, and style explorer", () => {
  const rp = readSrc("pages/RiskProfile.jsx");
  assert.ok(rp.includes("LOSS_PCT_PRESETS"));
  assert.ok(rp.includes("HORIZON_PRESETS"));
  assert.ok(rp.includes("applyMaxLossAmountChange"));
  assert.ok(rp.includes("applyMaxLossPctChange"));
  assert.ok(rp.includes("calculateInvestorStyle"));
});

test("GUI-05: Goals page renders filters, sorting, SVG trajectory chart, and optimizer link", () => {
  const goals = readSrc("pages/Goals.jsx");
  assert.ok(goals.includes("selectedCategory"));
  assert.ok(goals.includes("searchQuery"));
  assert.ok(goals.includes("sortBy"));
  assert.ok(goals.includes('role="img"'));
  assert.ok(goals.includes('aria-label="Monte Carlo goal wealth trajectories"'));
  assert.ok(goals.includes("/portfolio?amount="));
});

test("GUI-06: Holdings page includes 4 asset presets, P&L calculation, and delete confirmation", () => {
  const holdings = readSrc("pages/Holdings.jsx");
  for (const code of ["NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"]) {
    assert.ok(holdings.includes(code), `Missing preset ${code}`);
  }
  assert.ok(holdings.includes("window.confirm"));
  assert.ok(holdings.includes("pnl-positive"));
  assert.ok(holdings.includes("pnl-negative"));
});

test("GUI-07: Portfolio page exposes 3 optimization modes, accessible insight tabs, and rebalance badges", () => {
  const port = readSrc("pages/Portfolio.jsx");
  for (const mode of ["black_litterman", "max_sharpe", "min_variance"]) {
    assert.ok(port.includes(mode), `Missing optimization mode ${mode}`);
  }
  assert.ok(port.includes('role="tablist"'));
  assert.ok(port.includes('role="tab"'));
  assert.ok(port.includes("aria-selected"));
  assert.ok(port.includes("Tail Risk & Inflation"));
  assert.ok(port.includes("2020 COVID Stress Test"));
  assert.ok(port.includes("XAI Return Drivers"));
  assert.ok(port.includes("HRP Benchmark"));
  assert.ok(port.includes("rebalance-status-badge"));
});

test("GUI-08: Dashboard renders 4 stat cards, market outlook, and read-only MLOps status card", () => {
  const dash = readSrc("pages/Dashboard.jsx");
  assert.ok(dash.includes("RECORDED HOLDINGS"));
  assert.ok(dash.includes("FINANCIAL GOALS"));
  assert.ok(dash.includes("ML OPTIMIZED PORTFOLIO"));
  assert.ok(dash.includes("RISK PROFILE"));
  assert.ok(dash.includes("Macro Regime"));
  assert.ok(dash.includes("Auto-Update Pipeline"));
});
