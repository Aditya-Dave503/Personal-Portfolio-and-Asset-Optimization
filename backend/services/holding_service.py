
from decimal import Decimal, InvalidOperation
import math
import re

from sqlalchemy.orm import Session

from models.holding import Holding


# Assets accepted by the current Indian portfolio optimizer
OPTIMIZER_SUPPORTED_ASSETS = {
    "NIFTY_EQUITIES",
    "MUTUAL_FUNDS",
    "MCX_GOLD",
    "GOVT_10Y_GSEC",
}


_API_TO_ASSET = {
    "STOCK": ("NIFTY_EQUITIES", "Equities"),
    "MF": ("MUTUAL_FUNDS", "Mutual Funds"),
    "GOLD": ("MCX_GOLD", "Precious Metals"),
    "BOND": ("GOVT_10Y_GSEC", "Government Bonds"),
}
_CODE_TO_API = {code: api_type for api_type, (code, _) in _API_TO_ASSET.items()}


class HoldingValidationError(ValueError):
    """Raised when holding data is invalid."""


class HoldingNotFoundError(LookupError):
    """Raised when a holding does not exist for the specified user."""


def _serialize_holding_for_api(holding: Holding) -> dict:
    return {
        "id": holding.id,
        "user_id": holding.user_id,
        "asset_type": _CODE_TO_API.get(holding.asset_code, "STOCK"),
        "name": holding.instrument_name,
        "units": holding.quantity,
        "invested_value": holding.purchase_value,
    }


def is_optimizer_supported_asset(asset_code: str) -> bool:
    """Check whether an asset is supported by the current optimizer."""
    return asset_code in OPTIMIZER_SUPPORTED_ASSETS


def _validate_holding_data(data: dict) -> dict:
    """Validate and normalize holding fields."""

    required_fields = {
        "asset_code",
        "asset_class",
        "instrument_name",
        "quantity",
        "purchase_value",
        "current_value",
    }

    if set(data) != required_fields:
        raise HoldingValidationError("Invalid holding fields")

    asset_code = data["asset_code"]
    asset_class = data["asset_class"]
    instrument_name = data["instrument_name"]

    if not isinstance(asset_code, str):
        raise HoldingValidationError("Invalid asset code")

    asset_code = asset_code.strip().upper()

    if not re.fullmatch(r"[A-Z0-9_]{1,50}", asset_code):
        raise HoldingValidationError("Invalid asset code")

    for field_name, value, max_length in [
        ("asset_class", asset_class, 100),
        ("instrument_name", instrument_name, 150),
    ]:
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value.strip()) > max_length
        ):
            raise HoldingValidationError(
                f"Invalid {field_name.replace('_', ' ')}"
            )

    normalized = {
        "asset_code": asset_code,
        "asset_class": asset_class.strip(),
        "instrument_name": instrument_name.strip(),
    }

    for field_name in ("quantity", "purchase_value", "current_value"):
        value = data[field_name]

        if isinstance(value, bool):
            raise HoldingValidationError(f"Invalid {field_name}")

        try:
            number = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError):
            raise HoldingValidationError(f"Invalid {field_name}")

        if not number.is_finite():
            raise HoldingValidationError(f"Invalid {field_name}")

        if field_name == "quantity" and number <= 0:
            raise HoldingValidationError("Quantity must be positive")

        if field_name != "quantity" and number < 0:
            raise HoldingValidationError(
                f"{field_name} cannot be negative"
            )

        normalized[field_name] = number

    return normalized


def create_holding(
    db: Session,
    user_id: int,
    data_payload=None,
    *,
    asset_code: str | None = None,
    asset_class: str | None = None,
    instrument_name: str | None = None,
    quantity=None,
    purchase_value=None,
    current_value=None,
) -> Holding | dict:
    """Create a holding belonging to a specific user."""

    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise HoldingValidationError("Invalid user ID")

    from_api = data_payload is not None
    if from_api:
        mapped_code, mapped_class = _API_TO_ASSET.get(
            data_payload.asset_type, ("NIFTY_EQUITIES", "Equities")
        )
        asset_code = mapped_code
        asset_class = mapped_class
        instrument_name = data_payload.name
        quantity = data_payload.units
        purchase_value = data_payload.invested_value
        current_value = data_payload.invested_value

    data = _validate_holding_data({
        "asset_code": asset_code,
        "asset_class": asset_class,
        "instrument_name": instrument_name,
        "quantity": quantity,
        "purchase_value": purchase_value,
        "current_value": current_value,
    })

    holding = Holding(user_id=user_id, **data)

    try:
        db.add(holding)
        db.commit()
        db.refresh(holding)
    except Exception:
        db.rollback()
        raise

    return _serialize_holding_for_api(holding) if from_api else holding


def get_holdings(db: Session, user_id: int) -> list[Holding]:
    """Get all holdings belonging to a user."""

    return (
        db.query(Holding)
        .filter(Holding.user_id == user_id)
        .order_by(Holding.id)
        .all()
    )


def list_holdings(db: Session, user_id: int) -> list[dict]:
    """List holdings formatted for the REST API schema."""
    return [_serialize_holding_for_api(h) for h in get_holdings(db, user_id)]


def get_holding(
    db: Session,
    user_id: int,
    holding_id: int,
) -> Holding | None:
    """Get a specific holding only if it belongs to the user."""

    return (
        db.query(Holding)
        .filter(
            Holding.user_id == user_id,
            Holding.id == holding_id,
        )
        .first()
    )


def update_holding(
    db: Session,
    user_id: int,
    holding_id: int,
    updates,
) -> Holding | dict:
    """Update a holding only if it belongs to the user."""

    holding = get_holding(db, user_id, holding_id)

    if holding is None:
        raise HoldingNotFoundError("Holding not found")

    from_api = hasattr(updates, "model_dump")
    if from_api:
        raw_updates = updates.model_dump(exclude_unset=True)
        mapped_updates = {}
        if "asset_type" in raw_updates:
            mapped_code, mapped_class = _API_TO_ASSET.get(
                raw_updates["asset_type"], ("NIFTY_EQUITIES", "Equities")
            )
            mapped_updates["asset_code"] = mapped_code
            mapped_updates["asset_class"] = mapped_class
        if "name" in raw_updates:
            mapped_updates["instrument_name"] = raw_updates["name"]
        if "units" in raw_updates:
            mapped_updates["quantity"] = raw_updates["units"]
        if "invested_value" in raw_updates:
            mapped_updates["purchase_value"] = raw_updates["invested_value"]
            mapped_updates["current_value"] = raw_updates["invested_value"]
        updates_dict = mapped_updates
    else:
        updates_dict = updates

    allowed_fields = {
        "asset_code",
        "asset_class",
        "instrument_name",
        "quantity",
        "purchase_value",
        "current_value",
    }

    if not isinstance(updates_dict, dict) or not updates_dict:
        raise HoldingValidationError("No valid update data provided")

    if not set(updates_dict).issubset(allowed_fields):
        raise HoldingValidationError("Unsupported update fields")

    current_data = {
        field: getattr(holding, field)
        for field in allowed_fields
    }

    current_data.update(updates_dict)

    validated_data = _validate_holding_data(current_data)

    try:
        for field, value in validated_data.items():
            setattr(holding, field, value)

        db.commit()
        db.refresh(holding)
    except Exception:
        db.rollback()
        raise

    return _serialize_holding_for_api(holding) if from_api else holding


def delete_holding(
    db: Session,
    user_id: int,
    holding_id: int,
) -> None:
    """Delete a holding only if it belongs to the user."""

    holding = get_holding(db, user_id, holding_id)

    if holding is None:
        raise HoldingNotFoundError("Holding not found")

    try:
        db.delete(holding)
        db.commit()
    except Exception:
        db.rollback()
        raise
