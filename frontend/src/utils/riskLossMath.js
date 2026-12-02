export function hydrateRiskForm(profile) {
  const lossAmt = Number(profile?.max_loss_amount || 0);
  const pct =
    profile?.max_loss_percentage !== null && profile?.max_loss_percentage !== undefined
      ? Number(profile.max_loss_percentage)
      : null;

  const maxLoss = lossAmt > 0 ? String(lossAmt) : "";
  const horizon = String(profile?.investment_horizon_years ?? "5");

  if (pct !== null && pct > 0 && lossAmt > 0) {
    return {
      maxLoss,
      horizon,
      maxLossPct: String(Number(pct.toFixed(2))),
      refInvestment: String(Math.round((lossAmt * 100) / pct)),
    };
  }

  return {
    maxLoss,
    horizon,
    maxLossPct: "",
    refInvestment: "",
  };
}

export function applyRefInvestmentChange(newRefVal, currentMaxLoss, currentMaxLossPct) {
  const inv = Number(newRefVal);
  const pct = Number(currentMaxLossPct);
  const amt = Number(currentMaxLoss);

  if (inv > 0 && pct > 0 && pct <= 100) {
    return {
      refInvestment: newRefVal,
      maxLoss: ((inv * pct) / 100).toFixed(2),
      maxLossPct: currentMaxLossPct,
    };
  }

  if (inv > 0 && amt > 0 && amt <= inv) {
    return {
      refInvestment: newRefVal,
      maxLoss: currentMaxLoss,
      maxLossPct: ((amt / inv) * 100).toFixed(2),
    };
  }

  return {
    refInvestment: newRefVal,
    maxLoss: currentMaxLoss,
    maxLossPct: currentMaxLossPct,
  };
}

export function applyMaxLossAmountChange(newLossVal, currentRefInvestment, currentMaxLossPct) {
  const amt = Number(newLossVal);
  const inv = Number(currentRefInvestment);

  if (inv > 0 && amt > 0) {
    return {
      maxLoss: newLossVal,
      maxLossPct: ((amt / inv) * 100).toFixed(2),
      refInvestment: currentRefInvestment,
    };
  }

  return {
    maxLoss: newLossVal,
    maxLossPct: currentRefInvestment ? currentMaxLossPct : "",
    refInvestment: currentRefInvestment,
  };
}

export function applyMaxLossPctChange(newPctVal, currentRefInvestment, currentMaxLoss) {
  const pct = Number(newPctVal);
  const inv = Number(currentRefInvestment);
  const amt = Number(currentMaxLoss);

  if (inv > 0 && pct > 0 && pct <= 100) {
    return {
      maxLossPct: newPctVal,
      maxLoss: ((inv * pct) / 100).toFixed(2),
      refInvestment: currentRefInvestment,
      warning: "",
    };
  }

  // Legacy profile where reference investment amount is blank: derive consistent
  // implied reference capital from currentMaxLoss so all three fields stay synced.
  if (!currentRefInvestment && amt > 0 && pct > 0 && pct <= 100) {
    return {
      maxLossPct: newPctVal,
      maxLoss: currentMaxLoss,
      refInvestment: ((amt * 100) / pct).toFixed(2),
      warning: "",
    };
  }

  return {
    maxLossPct: newPctVal,
    maxLoss: currentMaxLoss,
    refInvestment: currentRefInvestment,
    warning:
      newPctVal && !currentRefInvestment
        ? "Enter your Planned Investment Amount to calculate the rupee loss from this percentage."
        : "",
  };
}

export function buildAndValidateRiskPayload({
  maxLoss,
  maxLossPct,
  refInvestment,
  horizon,
}) {
  const lossAmountNum = Number(maxLoss);
  const horizonNum = Number(horizon);
  const refInvNum = Number(refInvestment);
  const pctNum = Number(maxLossPct);

  if (!lossAmountNum || !Number.isFinite(lossAmountNum) || lossAmountNum <= 0) {
    return { error: "Please enter a valid maximum loss amount greater than zero." };
  }
  if (!horizonNum || !Number.isInteger(horizonNum) || horizonNum < 1) {
    return { error: "Investment horizon must be a whole number of at least 1 year." };
  }
  if (refInvestment !== "" && (!refInvNum || !Number.isFinite(refInvNum) || refInvNum <= 0)) {
    return { error: "Planned investment amount must be greater than zero." };
  }
  if (refInvNum > 0 && lossAmountNum > refInvNum) {
    return { error: "Maximum loss amount cannot exceed the planned investment amount." };
  }
  if (maxLossPct !== "") {
    if (!Number.isFinite(pctNum) || pctNum <= 0 || pctNum > 100) {
      return { error: "Maximum loss percentage must be between 0.01% and 100%." };
    }
    if (!refInvNum || refInvNum <= 0) {
      return {
        error:
          "Please enter your Planned Investment Amount when specifying a maximum loss percentage.",
      };
    }
    const expectedPct = (lossAmountNum / refInvNum) * 100;
    if (Math.abs(expectedPct - pctNum) > 0.05) {
      return {
        error:
          "Maximum loss percentage must match (Maximum Loss Amount / Planned Investment Amount) × 100.",
      };
    }
  }

  const payload = {
    max_loss_amount: Number(lossAmountNum.toFixed(2)),
    investment_horizon_years: horizonNum,
  };
  if (refInvNum > 0) {
    payload.reference_investment_amount = Number(refInvNum.toFixed(2));
    payload.max_loss_percentage = Number(((lossAmountNum / refInvNum) * 100).toFixed(2));
  }

  return { payload, error: "" };
}
