import test from "node:test";
import assert from "node:assert/strict";

import {
  DEFAULT_TIMEOUT_MS,
  OPTIMIZATION_TIMEOUT_MS,
  ApiError,
  apiRequest,
  analyticsApi,
  portfoliosApi,
  mlopsApi,
} from "../src/services/api.js";
import cronHandler from "../api/cron-mlops.js";
import {
  hydrateRiskForm,
  applyRefInvestmentChange,
  applyMaxLossAmountChange,
  applyMaxLossPctChange,
  buildAndValidateRiskPayload,
} from "../src/utils/riskLossMath.js";

test("API request timeout defaults and AbortController cancellation", async () => {
  assert.equal(DEFAULT_TIMEOUT_MS, 30000);
  assert.equal(OPTIMIZATION_TIMEOUT_MS, 60000);

  const originalFetch = globalThis.fetch;
  let capturedSignal = null;
  let capturedHeaders = null;

  globalThis.fetch = async (_url, options) => {
    capturedSignal = options.signal;
    capturedHeaders = options.headers;
    return new Promise((_resolve, reject) => {
      options.signal.addEventListener("abort", () => {
        const err = new Error("The operation was aborted");
        err.name = "AbortError";
        reject(err);
      });
    });
  };

  try {
    await assert.rejects(
      () => apiRequest("/api/v1/holdings/", { token: "jwt-token-123", timeoutMs: 25 }),
      (err) => {
        assert.ok(err instanceof ApiError);
        assert.equal(err.status, 408);
        assert.match(err.message, /timed out/i);
        return true;
      }
    );
    assert.ok(capturedSignal instanceof AbortSignal);
    assert.equal(capturedSignal.aborted, true);
    assert.equal(capturedHeaders.Authorization, "Bearer jwt-token-123");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("portfoliosApi.optimize passes extended timeout and preserves auth and error handling", async () => {
  const originalFetch = globalThis.fetch;
  const originalSetTimeout = globalThis.setTimeout;
  const recordedTimeouts = [];

  globalThis.setTimeout = (fn, ms, ...args) => {
    recordedTimeouts.push(ms);
    return originalSetTimeout(fn, ms, ...args);
  };

  globalThis.fetch = async (_url, options) => {
    assert.equal(options.method, "POST");
    assert.equal(options.headers.Authorization, "Bearer opt-token");
    return new Response(JSON.stringify({ detail: "Optimization failed" }), {
      status: 422,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    await assert.rejects(
      () =>
        portfoliosApi.optimize("opt-token", {
          investment_amount: 100000,
          optimization_mode: "max_sharpe",
        }),
      (err) => {
        assert.ok(err instanceof ApiError);
        assert.equal(err.status, 422);
        assert.equal(err.message, "Optimization failed");
        return true;
      }
    );
    assert.ok(recordedTimeouts.includes(OPTIMIZATION_TIMEOUT_MS));
  } finally {
    globalThis.fetch = originalFetch;
    globalThis.setTimeout = originalSetTimeout;
  }
});

test("Legacy profile with null max_loss_percentage hydrates cleanly and updates consistently on preset click", () => {
  const legacyProfile = {
    max_loss_amount: 25000,
    investment_horizon_years: 5,
    max_loss_percentage: null,
  };

  const hydrated = hydrateRiskForm(legacyProfile);
  assert.equal(hydrated.maxLoss, "25000");
  assert.equal(hydrated.horizon, "5");
  assert.equal(hydrated.maxLossPct, "");
  assert.equal(hydrated.refInvestment, "");

  // Selecting a 10% preset when refInvestment was empty derives consistent refInvestment (25000 / 0.10 = 250000.00)
  const afterPreset = applyMaxLossPctChange("10", hydrated.refInvestment, hydrated.maxLoss);
  assert.equal(afterPreset.maxLossPct, "10");
  assert.equal(afterPreset.maxLoss, "25000");
  assert.equal(afterPreset.refInvestment, "250000.00");
  assert.equal(afterPreset.warning, "");

  const validation = buildAndValidateRiskPayload({
    ...hydrated,
    ...afterPreset,
  });
  assert.equal(validation.error, "");
  assert.deepEqual(validation.payload, {
    max_loss_amount: 25000,
    investment_horizon_years: 5,
    reference_investment_amount: 250000,
    max_loss_percentage: 10,
  });
});

test("Existing profile preserves data and recalculates consistently across investment and rupee changes", () => {
  const existingProfile = {
    max_loss_amount: 50000,
    investment_horizon_years: 7,
    max_loss_percentage: 10,
  };

  const hydrated = hydrateRiskForm(existingProfile);
  assert.equal(hydrated.maxLoss, "50000");
  assert.equal(hydrated.horizon, "7");
  assert.equal(hydrated.maxLossPct, "10");
  assert.equal(hydrated.refInvestment, "500000");

  const withRef = applyRefInvestmentChange("500000", "25000", "10");
  assert.equal(withRef.refInvestment, "500000");
  assert.equal(withRef.maxLossPct, "10");
  assert.equal(withRef.maxLoss, "50000.00");

  const withAmount = applyMaxLossAmountChange("75000", withRef.refInvestment, withRef.maxLossPct);
  assert.equal(withAmount.maxLoss, "75000");
  assert.equal(withAmount.maxLossPct, "15.00");
});

test("Risk profile validation preserves legacy rupee-only updates and rejects inconsistent values", () => {
  const legacyOnly = buildAndValidateRiskPayload({
    maxLoss: "30000",
    maxLossPct: "",
    refInvestment: "",
    horizon: "3",
  });
  assert.equal(legacyOnly.error, "");
  assert.deepEqual(legacyOnly.payload, {
    max_loss_amount: 30000,
    investment_horizon_years: 3,
  });

  const inconsistent = buildAndValidateRiskPayload({
    maxLoss: "50000",
    maxLossPct: "10",
    refInvestment: "250000",
    horizon: "5",
  });
  assert.equal(inconsistent.payload, undefined);
  assert.match(inconsistent.error, /must match/i);

  const exceedingLoss = buildAndValidateRiskPayload({
    maxLoss: "300000",
    maxLossPct: "120",
    refInvestment: "250000",
    horizon: "5",
  });
  assert.equal(exceedingLoss.payload, undefined);
  assert.match(exceedingLoss.error, /cannot exceed/i);
});

test("analyticsApi sends expected endpoints, auth headers, and propagates ApiError on 404", async () => {
  const originalFetch = globalThis.fetch;
  const calls = [];

  globalThis.fetch = async (url, options) => {
    calls.push({ url, method: options.method, auth: options.headers.Authorization, body: options.body });
    if (url.includes("/rebalance")) {
      return new Response(JSON.stringify({ detail: "Not Found" }), {
        status: 404,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ ok: true }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    await analyticsApi.getMarketOutlook("tok-1");
    await analyticsApi.simulateGoal("tok-1", { target_amount: 500000, horizon_years: 5 });
    await analyticsApi.getPortfolioInsights("tok-1", 42, 6.0);

    await assert.rejects(
      () => analyticsApi.getPortfolioRebalance("tok-1", 42, 5.0),
      (err) => err instanceof ApiError && err.status === 404
    );

    assert.equal(calls.length, 4);
    assert.match(calls[0].url, /\/api\/v1\/analytics\/market-outlook$/);
    assert.equal(calls[0].method, "GET");
    assert.equal(calls[1].method, "POST");
    assert.match(calls[1].url, /\/api\/v1\/analytics\/goals\/simulate$/);
    assert.match(calls[2].url, /\/api\/v1\/analytics\/portfolios\/42\/insights\?cpi_inflation_rate_pct=6$/);
    assert.match(calls[3].url, /\/api\/v1\/analytics\/portfolios\/42\/rebalance\?threshold_pct=5$/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("mlopsApi calls settings and sync endpoints with auth token", async () => {
  const originalFetch = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, method: options.method, headers: options.headers, body: options.body });
    return new Response(JSON.stringify({ auto_update_enabled: false, can_manage: true, last_status: "IDLE" }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  try {
    const s = await mlopsApi.getSettings("jwt-abc");
    assert.equal(s.auto_update_enabled, false);
    await mlopsApi.updateSettings("jwt-abc", { auto_update_enabled: true });
    await mlopsApi.syncNow("jwt-abc", { run_sync: false });

    assert.equal(calls[0].method, "GET");
    assert.match(calls[0].url, /\/api\/v1\/mlops\/settings$/);
    assert.equal(calls[1].method, "PATCH");
    assert.equal(calls[2].method, "POST");
    assert.match(calls[2].url, /\/api\/v1\/mlops\/sync-and-train$/);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("Vercel cron handler rejects unauthorized requests and relays valid cron trigger", async () => {
  const originalFetch = globalThis.fetch;
  const prevSecret = process.env.CRON_SECRET;
  const prevUrl = process.env.BACKEND_API_URL;
  process.env.CRON_SECRET = "test-cron-secret";
  process.env.BACKEND_API_URL = "https://optiwealth-api.onrender.com";

  function makeRes() {
    const out = { statusCode: null, body: null };
    return {
      out,
      status(code) {
        out.statusCode = code;
        return {
          json(payload) {
            out.body = payload;
            return out;
          },
        };
      },
    };
  }

  try {
    const rUnauth = makeRes();
    await cronHandler({ headers: { authorization: "Bearer wrong" } }, rUnauth);
    assert.equal(rUnauth.out.statusCode, 401);

    let forwarded = null;
    globalThis.fetch = async (url, options) => {
      forwarded = { url, options };
      return new Response(JSON.stringify({ status: "QUEUED" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    };

    const rOk = makeRes();
    await cronHandler({ headers: { authorization: "Bearer test-cron-secret" } }, rOk);
    assert.equal(rOk.out.statusCode, 200);
    assert.equal(rOk.out.body.status, "QUEUED");
    assert.equal(forwarded.url, "https://optiwealth-api.onrender.com/api/v1/mlops/sync-and-train");
    assert.equal(forwarded.options.headers["X-Cron-Secret"], "test-cron-secret");
  } finally {
    globalThis.fetch = originalFetch;
    process.env.CRON_SECRET = prevSecret;
    process.env.BACKEND_API_URL = prevUrl;
  }
});
