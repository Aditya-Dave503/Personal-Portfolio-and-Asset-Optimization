from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


TWO_PLACES = Decimal("0.01")
HUNDRED = Decimal("100")


def to_finite_decimal(value, field_name: str) -> Decimal:
    """Convert numeric input into a finite Decimal or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid {field_name}")

    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {field_name}") from exc

    if not number.is_finite():
        raise ValueError(f"Invalid {field_name}")

    return number


def calculate_max_loss_percentage(
    max_loss_amount,
    investment_amount,
) -> Decimal:
    """
    Calculate Maximum Loss Percentage = (Maximum Loss Amount / Investment Amount) * 100.
    Returns a percentage value in (0, 100] rounded to 2 decimal places.
    """
    loss_amt = to_finite_decimal(max_loss_amount, "maximum loss amount")
    inv_amt = to_finite_decimal(investment_amount, "investment amount")

    if inv_amt <= 0:
        raise ValueError("Investment amount must be positive")
    if loss_amt <= 0:
        raise ValueError("Maximum loss amount must be positive")
    if loss_amt > inv_amt:
        raise ValueError("Maximum loss amount cannot exceed investment amount")

    pct = (loss_amt / inv_amt) * HUNDRED
    return pct.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def calculate_max_loss_amount(
    investment_amount,
    max_loss_percentage,
) -> Decimal:
    """
    Calculate Maximum Loss Amount = Investment Amount * (Maximum Loss Percentage / 100).
    Returns an INR amount rounded to 2 decimal places.
    """
    inv_amt = to_finite_decimal(investment_amount, "investment amount")
    loss_pct = to_finite_decimal(max_loss_percentage, "maximum loss percentage")

    if inv_amt <= 0:
        raise ValueError("Investment amount must be positive")
    if loss_pct <= 0 or loss_pct > HUNDRED:
        raise ValueError("Maximum loss percentage must be greater than 0 and at most 100")

    amount = inv_amt * (loss_pct / HUNDRED)
    return amount.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def percentage_to_decimal_fraction(max_loss_percentage) -> float:
    """Convert a percentage value (e.g. 10 for 10%) to a decimal fraction (0.10)."""
    loss_pct = to_finite_decimal(max_loss_percentage, "maximum loss percentage")
    if loss_pct <= 0 or loss_pct > HUNDRED:
        raise ValueError("Maximum loss percentage must be greater than 0 and at most 100")
    return float(loss_pct / HUNDRED)


def resolve_effective_loss_bounds(
    investment_amount,
    stored_max_loss_amount,
    stored_max_loss_percentage=None,
) -> tuple[Decimal, Decimal, float]:
    """
    Resolve effective (max_loss_amount, max_loss_percentage, tolerance_decimal)
    for a given investment_amount.

    - When stored_max_loss_percentage is set, keep that percentage constant and
      compute max_loss_amount = investment_amount * (max_loss_percentage / 100).
    - When stored_max_loss_percentage is None (legacy records without a stored
      percentage), treat stored_max_loss_amount as the fixed INR limit and
      compute max_loss_percentage = (max_loss_amount / investment_amount) * 100.
    """
    inv_amt = to_finite_decimal(investment_amount, "investment amount")
    if inv_amt <= 0:
        raise ValueError("Investment amount must be positive")

    if stored_max_loss_percentage is not None:
        loss_pct = to_finite_decimal(stored_max_loss_percentage, "maximum loss percentage")
        if loss_pct <= 0 or loss_pct > HUNDRED:
            raise ValueError("Maximum loss percentage must be greater than 0 and at most 100")
        effective_amount = calculate_max_loss_amount(inv_amt, loss_pct)
        tolerance_decimal = float(loss_pct / HUNDRED)
        return effective_amount, loss_pct.quantize(TWO_PLACES, rounding=ROUND_HALF_UP), tolerance_decimal

    if stored_max_loss_amount is None:
        raise ValueError("Maximum loss amount is missing")

    loss_amt = to_finite_decimal(stored_max_loss_amount, "maximum loss amount")
    if loss_amt <= 0 or loss_amt > inv_amt:
        raise ValueError("Maximum loss must be positive and cannot exceed investment amount")

    loss_pct = calculate_max_loss_percentage(loss_amt, inv_amt)
    tolerance_decimal = float(loss_amt / inv_amt)
    return loss_amt.quantize(TWO_PLACES, rounding=ROUND_HALF_UP), loss_pct, tolerance_decimal
