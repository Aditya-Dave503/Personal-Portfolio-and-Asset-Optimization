from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from core.database import get_db
from core.security import get_current_user_id
from schemas.risk_profile import (
    RiskProfileCreate,
    RiskProfileResponse,
    RiskProfileUpdate,
)
from services.risk_profile_service import (
    RiskProfileNotFoundError,
    RiskProfileValidationError,
    RiskScoringError,
    create_risk_profile,
    get_risk_profile,
    update_risk_profile,
)


router = APIRouter(
    prefix="/risk-profiles",
    tags=["Risk Profiles"]
)


@router.post(
    "/",
    response_model=RiskProfileResponse,
    status_code=201
)
def create_profile(
    profile_data: RiskProfileCreate,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db)
):
    existing_profile = get_risk_profile(db, user_id)

    if existing_profile:
        raise HTTPException(
            status_code=409,
            detail="Risk profile already exists"
        )

    try:
        return create_risk_profile(
            db,
            user_id,
            profile_data
        )
    except RiskProfileValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RiskScoringError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get(
    "/me",
    response_model=RiskProfileResponse
)
def get_my_profile(
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db)
):
    profile = get_risk_profile(db, user_id)

    if profile is None:
        raise HTTPException(
            status_code=404,
            detail="Risk profile not found"
        )

    return profile


@router.patch(
    "/me",
    response_model=RiskProfileResponse
)
def update_my_profile(
    profile_data: RiskProfileUpdate,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db)
):
    try:
        return update_risk_profile(db, user_id, profile_data)
    except RiskProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RiskProfileValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RiskScoringError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
