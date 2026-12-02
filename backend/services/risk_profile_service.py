import inspect
import math

from sqlalchemy.orm import Session

from core.risk_math import (
    calculate_max_loss_amount,
    calculate_max_loss_percentage,
    percentage_to_decimal_fraction,
)
from models.risk_profile import RiskProfile
from schemas.risk_profile import RiskProfileCreate, RiskProfileUpdate
from ml.risk_profiler import get_calculated_risk_score


class RiskProfileValidationError(Exception):
    """Raised when risk profile inputs are invalid."""


class RiskProfileNotFoundError(Exception):
    """Raised when a risk profile does not exist for the user."""


class RiskScoringError(Exception):
    """Raised when ML risk scoring fails or returns an invalid score."""


def _validate_user_id(user_id: int) -> None:
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise RiskProfileValidationError("Invalid user ID")


def _validate_horizon(horizon: int) -> None:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise RiskProfileValidationError(
            "Investment horizon must be a positive integer"
        )


def _validate_max_loss_amount(max_loss) -> float:
    if (
        isinstance(max_loss, bool)
        or not isinstance(max_loss, (int, float))
        or not math.isfinite(max_loss)
        or max_loss <= 0
    ):
        raise RiskProfileValidationError(
            "Maximum loss amount must be a positive finite number"
        )
    return float(max_loss)


def _validate_max_loss_percentage(max_loss_pct) -> float | None:
    if max_loss_pct is None:
        return None
    if (
        isinstance(max_loss_pct, bool)
        or not isinstance(max_loss_pct, (int, float))
        or not math.isfinite(max_loss_pct)
        or max_loss_pct <= 0
        or max_loss_pct > 100
    ):
        raise RiskProfileValidationError(
            "Maximum loss percentage must be greater than 0 and at most 100"
        )
    return round(float(max_loss_pct), 2)


def _compute_risk_score(
    *,
    horizon: int,
    max_loss: float,
    max_loss_percentage: float | None = None,
) -> int:
    try:
        sig = inspect.signature(get_calculated_risk_score)
        accepts_pct = (
            "max_loss_tolerance_pct" in sig.parameters
            or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        )
        if max_loss_percentage is not None and accepts_pct:
            risk_score = get_calculated_risk_score(
                investment_horizon_years=horizon,
                max_loss_amount=max_loss,
                max_loss_tolerance_pct=percentage_to_decimal_fraction(max_loss_percentage),
            )
        else:
            risk_score = get_calculated_risk_score(
                investment_horizon_years=horizon,
                max_loss_amount=max_loss,
            )
    except Exception as exc:
        raise RiskScoringError("Unable to calculate risk score") from exc

    if (
        isinstance(risk_score, bool)
        or not isinstance(risk_score, int)
        or not 1 <= risk_score <= 10
    ):
        raise RiskScoringError(
            "ML model returned an invalid risk score"
        )

    return risk_score


def create_risk_profile(
    db: Session,
    user_id: int,
    profile_data: RiskProfileCreate,
):
    _validate_user_id(user_id)

    horizon = profile_data.investment_horizon_years
    _validate_horizon(horizon)

    raw_loss_pct = getattr(profile_data, "max_loss_percentage", None)
    ref_amount = getattr(profile_data, "reference_investment_amount", None)

    if ref_amount is not None:
        if (
            isinstance(ref_amount, bool)
            or not isinstance(ref_amount, (int, float))
            or not math.isfinite(ref_amount)
            or ref_amount <= 0
        ):
            raise RiskProfileValidationError("Reference investment amount must be positive")

        if profile_data.max_loss_amount is not None:
            max_loss = _validate_max_loss_amount(profile_data.max_loss_amount)
            try:
                computed_pct = float(calculate_max_loss_percentage(max_loss, ref_amount))
            except ValueError as exc:
                raise RiskProfileValidationError(str(exc)) from exc
            if raw_loss_pct is not None and abs(computed_pct - float(raw_loss_pct)) > 0.05:
                raise RiskProfileValidationError(
                    "Maximum loss percentage does not match maximum loss amount and investment amount"
                )
            max_loss_pct = computed_pct
        elif raw_loss_pct is not None:
            max_loss_pct = _validate_max_loss_percentage(raw_loss_pct)
            try:
                max_loss = float(calculate_max_loss_amount(ref_amount, max_loss_pct))
            except ValueError as exc:
                raise RiskProfileValidationError(str(exc)) from exc
        else:
            raise RiskProfileValidationError("Provide max_loss_amount or max_loss_percentage")
    else:
        if profile_data.max_loss_amount is None:
            raise RiskProfileValidationError("Maximum loss amount is required")
        max_loss = _validate_max_loss_amount(profile_data.max_loss_amount)
        max_loss_pct = _validate_max_loss_percentage(raw_loss_pct)

    risk_score = _compute_risk_score(
        horizon=horizon,
        max_loss=max_loss,
        max_loss_percentage=max_loss_pct,
    )

    profile = RiskProfile(
        user_id=user_id,
        max_loss_amount=max_loss,
        max_loss_percentage=max_loss_pct,
        investment_horizon_years=horizon,
        calculated_risk_score=risk_score,
    )

    try:
        db.add(profile)
        db.commit()
        db.refresh(profile)
    except Exception:
        db.rollback()
        raise

    return profile


def get_risk_profile(db: Session, user_id: int):
    return (
        db.query(RiskProfile)
        .filter(RiskProfile.user_id == user_id)
        .first()
    )


def update_risk_profile(
    db: Session,
    user_id: int,
    profile_data: RiskProfileUpdate,
):
    _validate_user_id(user_id)

    profile = get_risk_profile(db, user_id)
    if profile is None:
        raise RiskProfileNotFoundError("Risk profile not found")

    fields_set = getattr(profile_data, "model_fields_set", set())
    if not fields_set:
        raise RiskProfileValidationError("At least one field must be provided")

    new_horizon = (
        profile_data.investment_horizon_years
        if "investment_horizon_years" in fields_set
        else profile.investment_horizon_years
    )
    _validate_horizon(new_horizon)

    ref_amount = getattr(profile_data, "reference_investment_amount", None)
    if "reference_investment_amount" in fields_set and ref_amount is not None:
        if (
            isinstance(ref_amount, bool)
            or not isinstance(ref_amount, (int, float))
            or not math.isfinite(ref_amount)
            or ref_amount <= 0
        ):
            raise RiskProfileValidationError("Reference investment amount must be positive")

    has_amount = "max_loss_amount" in fields_set and profile_data.max_loss_amount is not None
    has_pct = "max_loss_percentage" in fields_set

    if ref_amount is not None:
        if has_amount:
            new_max_loss = _validate_max_loss_amount(profile_data.max_loss_amount)
            try:
                computed_pct = float(calculate_max_loss_percentage(new_max_loss, ref_amount))
            except ValueError as exc:
                raise RiskProfileValidationError(str(exc)) from exc
            if has_pct and profile_data.max_loss_percentage is not None:
                if abs(computed_pct - float(profile_data.max_loss_percentage)) > 0.05:
                    raise RiskProfileValidationError(
                        "Maximum loss percentage does not match maximum loss amount and investment amount"
                    )
            new_max_loss_pct = computed_pct
        elif has_pct and profile_data.max_loss_percentage is not None:
            new_max_loss_pct = _validate_max_loss_percentage(profile_data.max_loss_percentage)
            try:
                new_max_loss = float(calculate_max_loss_amount(ref_amount, new_max_loss_pct))
            except ValueError as exc:
                raise RiskProfileValidationError(str(exc)) from exc
        else:
            new_max_loss = _validate_max_loss_amount(float(profile.max_loss_amount))
            try:
                new_max_loss_pct = float(calculate_max_loss_percentage(new_max_loss, ref_amount))
            except ValueError as exc:
                raise RiskProfileValidationError(str(exc)) from exc
    else:
        if has_amount:
            new_max_loss = _validate_max_loss_amount(profile_data.max_loss_amount)
        else:
            new_max_loss = _validate_max_loss_amount(float(profile.max_loss_amount))

        if has_pct:
            new_max_loss_pct = _validate_max_loss_percentage(profile_data.max_loss_percentage)
        elif has_amount:
            new_max_loss_pct = None
        else:
            new_max_loss_pct = (
                float(profile.max_loss_percentage)
                if profile.max_loss_percentage is not None
                else None
            )

    new_risk_score = _compute_risk_score(
        horizon=new_horizon,
        max_loss=new_max_loss,
        max_loss_percentage=new_max_loss_pct,
    )

    profile.investment_horizon_years = new_horizon
    profile.max_loss_amount = new_max_loss
    profile.max_loss_percentage = new_max_loss_pct
    profile.calculated_risk_score = new_risk_score

    try:
        db.commit()
        db.refresh(profile)
    except Exception:
        db.rollback()
        raise

    return profile
