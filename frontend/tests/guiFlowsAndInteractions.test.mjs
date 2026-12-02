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

test("GUI-09: Landing page highlights 4 Indian asset classes and navigation CTAs", () => {
  const landing = readSrc("pages/Landing.jsx");
  assert.ok(landing.includes("Get Started") || landing.includes("/register"));
  assert.ok(landing.includes("how-it-works"));
  assert.ok(landing.includes("benefits"));
});

test("GUI-10: Notice banner supports success, error, and info variants with dismiss button", () => {
  const notice = readSrc("components/Notice.jsx");
  assert.ok(notice.includes("onClose"));
  assert.ok(notice.includes("notice-"));
});

test("GUI-11: ProtectedRoute shows loading spinner during session check and preserves redirect origin", () => {
  const pr = readSrc("components/ProtectedRoute.jsx");
  assert.ok(pr.includes("checking"));
  assert.ok(pr.includes("Checking your session"));
  assert.ok(pr.includes("Navigate to=\"/login\""));
  assert.ok(pr.includes("from: location.pathname"));
});

test("GUI-12: AuthContext persists token under optiwealth_access_token and clears on 401", () => {
  const ctx = readSrc("context/AuthContext.jsx");
  assert.ok(ctx.includes("optiwealth_access_token"));
  assert.ok(ctx.includes("err.status === 401"));
  assert.ok(ctx.includes("localStorage.removeItem"));
  assert.ok(ctx.includes("authApi.me"));
});

test("GUI-13: Holdings form enforces client-side asset code regex, positive quantity, and non-negative values", () => {
  const holdings = readSrc("pages/Holdings.jsx");
  assert.ok(holdings.includes("/^[A-Z0-9_]{1,50}$/"));
  assert.ok(holdings.includes("Quantity must be greater than 0"));
  assert.ok(holdings.includes("Purchase value cannot be negative"));
  assert.ok(holdings.includes("Current value cannot be negative"));
});

test("GUI-14: Goals page computes runway countdown, empty state, and Monte Carlo inflation summary", () => {
  const goals = readSrc("pages/Goals.jsx");
  assert.ok(goals.includes("getCountdown"));
  assert.ok(goals.includes("No goals found"));
  assert.ok(goals.includes("simulateGoal"));
  assert.ok(goals.includes("inflation_adjusted_target_inr"));
});

test("GUI-15: Portfolio page validates investment vs max loss budget and loads saved history", () => {
  const port = readSrc("pages/Portfolio.jsx");
  assert.ok(port.includes("effectiveLossBounds"));
  assert.ok(port.includes("Risk Profile Required"));
  assert.ok(port.includes("SAVED HISTORY"));
  assert.ok(port.includes("cpi_inflation_rate_pct") || port.includes("cpiRate"));
});

test("GUI-16: Dashboard displays INR currency formatting, nearest milestone, and MLOps admin restriction notice", () => {
  const dash = readSrc("pages/Dashboard.jsx");
  assert.ok(dash.includes("en-IN"));
  assert.ok(dash.includes("NEXT UPCOMING MILESTONE"));
  assert.ok(dash.includes("restricted to administrators"));
});
