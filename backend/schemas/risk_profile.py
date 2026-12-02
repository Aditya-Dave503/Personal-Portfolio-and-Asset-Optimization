from pydantic import BaseModel, Field, model_validator

from core.risk_math import (
    calculate_max_loss_amount,
    calculate_max_loss_percentage,
)


class RiskProfileCreate(BaseModel):
    max_loss_amount: float | None = Field(default=None, gt=0)
    max_loss_percentage: float | None = Field(default=None, gt=0, le=100)
    reference_investment_amount: float | None = Field(default=None, gt=0)
    investment_horizon_years: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_and_sync_loss_fields(self):
        if self.max_loss_amount is None and self.max_loss_percentage is None:
            raise ValueError("Provide either max_loss_amount or max_loss_percentage")

        if self.reference_investment_amount is not None:
            if self.max_loss_amount is not None and self.max_loss_percentage is not None:
                expected_pct = float(
                    calculate_max_loss_percentage(
                        self.max_loss_amount,
                        self.reference_investment_amount,
                    )
                )
                if abs(expected_pct - self.max_loss_percentage) > 0.05:
                    raise ValueError(
                        "max_loss_percentage must match (max_loss_amount / reference_investment_amount) * 100"
                    )
            elif self.max_loss_amount is not None:
                self.max_loss_percentage = float(
                    calculate_max_loss_percentage(
                        self.max_loss_amount,
                        self.reference_investment_amount,
                    )
                )
            elif self.max_loss_percentage is not None:
                self.max_loss_amount = float(
                    calculate_max_loss_amount(
                        self.reference_investment_amount,
                        self.max_loss_percentage,
                    )
                )
        elif self.max_loss_amount is None and self.max_loss_percentage is not None:
            raise ValueError(
                "reference_investment_amount is required when max_loss_amount is omitted"
            )

        return self


class RiskProfileUpdate(BaseModel):
    max_loss_amount: float | None = Field(default=None, gt=0)
    max_loss_percentage: float | None = Field(default=None, gt=0, le=100)
    reference_investment_amount: float | None = Field(default=None, gt=0)
    investment_horizon_years: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_update(self):
        if not self.model_fields_set:
            raise ValueError("At least one field must be provided")

        non_nullable = {"max_loss_amount", "investment_horizon_years", "reference_investment_amount"}
        for field in self.model_fields_set & non_nullable:
            if getattr(self, field) is None:
                raise ValueError(f"{field} cannot be null")

        if "max_loss_percentage" in self.model_fields_set and self.max_loss_percentage is None:
            if "max_loss_amount" not in self.model_fields_set:
                raise ValueError("max_loss_percentage cannot be null without max_loss_amount")

        if self.reference_investment_amount is not None:
            if self.max_loss_amount is not None and self.max_loss_percentage is not None:
                expected_pct = float(
                    calculate_max_loss_percentage(
                        self.max_loss_amount,
                        self.reference_investment_amount,
                    )
                )
                if abs(expected_pct - self.max_loss_percentage) > 0.05:
                    raise ValueError(
                        "max_loss_percentage must match (max_loss_amount / reference_investment_amount) * 100"
                    )
            elif self.max_loss_amount is not None:
                self.max_loss_percentage = float(
                    calculate_max_loss_percentage(
                        self.max_loss_amount,
                        self.reference_investment_amount,
                    )
                )
            elif self.max_loss_percentage is not None:
                self.max_loss_amount = float(
                    calculate_max_loss_amount(
                        self.reference_investment_amount,
                        self.max_loss_percentage,
                    )
                )

        return self


class RiskProfileResponse(BaseModel):
    id: int
    user_id: int
    calculated_risk_score: float | None
    max_loss_amount: float
    max_loss_percentage: float | None = None
    investment_horizon_years: int

    model_config = {
        "from_attributes": True
    }
