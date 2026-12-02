from datetime import datetime
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, field_validator, model_validator
import re


AssetCode = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=50),
]
AssetClass = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
InstrumentName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=150),
]


def _normalize_asset_code(value: str) -> str:
    normalized = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_]{1,50}", normalized):
        raise ValueError(
            "asset_code must contain only uppercase letters, numbers, and underscores"
        )
    return normalized


class HoldingCreate(BaseModel):
    asset_code: AssetCode
    asset_class: AssetClass
    instrument_name: InstrumentName
    quantity: Decimal = Field(gt=0, max_digits=18, decimal_places=6)
    purchase_value: Decimal = Field(ge=0, max_digits=14, decimal_places=2)
    current_value: Decimal = Field(ge=0, max_digits=14, decimal_places=2)

    @field_validator("asset_code")
    @classmethod
    def validate_asset_code(cls, v: str) -> str:
        return _normalize_asset_code(v)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "asset_code": "NIFTY_EQUITIES",
                "asset_class": "Equities",
                "instrument_name": "Nifty 50 Index ETF",
                "quantity": "10.000000",
                "purchase_value": "50000.00",
                "current_value": "54500.00",
            }]
        }
    }


class HoldingUpdate(BaseModel):
    asset_code: AssetCode | None = None
    asset_class: AssetClass | None = None
    instrument_name: InstrumentName | None = None
    quantity: Decimal | None = Field(default=None, gt=0, max_digits=18, decimal_places=6)
    purchase_value: Decimal | None = Field(default=None, ge=0, max_digits=14, decimal_places=2)
    current_value: Decimal | None = Field(default=None, ge=0, max_digits=14, decimal_places=2)

    @field_validator("asset_code")
    @classmethod
    def validate_asset_code(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _normalize_asset_code(v)

    @model_validator(mode="after")
    def validate_update(self):
        if not self.model_fields_set or any(
            getattr(self, field) is None for field in self.model_fields_set
        ):
            raise ValueError("Provide at least one non-null holding field")
        return self


class HoldingRead(BaseModel):
    id: int
    user_id: int
    asset_code: str
    asset_class: str
    instrument_name: str
    quantity: Decimal
    purchase_value: Decimal
    current_value: Decimal
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
